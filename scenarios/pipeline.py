"""One scenario run and scored: the design with two rule switches run on a world and scored like every other run, and a list of scenarios run on every seed."""

import numpy as np
import pandas as pd

from sim.payout import check_split, split_cash, make_payout_per_point, make_payouts
from sim.exchange import check_lock, split_points, make_point_value, settle_exchange
from sim.worker_auction import (draw_worker_auction, make_joins, make_worker_values, firm_totals, make_floor_values,
                                make_top_up_ratio, make_planned_crowding, make_points_bought, make_points_bid,
                                clear_worker_auction, make_worker_shares, make_ledger_round2, add_to_fund)
from sim.worker_equilibrium import find_equilibrium_crowding
from sim.outcomes import make_fund_point_value, make_wealth, divide_or_nan
from sim.sizes import make_workers_points_share, make_no_gift_block, make_worker_deal
from russia_program.replay import replay_world
from russia_program.vouchers import draw_voucher_program
from russia_program.pipeline import run_program, measure_design, measure_program

# SCOREBOARD: the columns every part's table shows, in the order of the objectives: price discovery; fair share; cash at fair value; revenue; the workers' claim; no concentration
SCOREBOARD = ["price_over_book", "outsiders_value_per_point_at_face", "workers_over_outsiders_at_face",
              "cash_for_a_point_over_point_value", "cash_raised_share", "state_cash_share", "workers_pay_over_value",
              "worker_blocks_sold_share", "gini_added_at_face"]
# DESIGN_MEASURES: the measures only the design has; nan by rule in a Russian row
DESIGN_MEASURES = ["worker_deal", "worker_blocks_sold_share", "joiners_value_per_point_at_face",
                   "joiners_value_per_point_at_cash_value", "buyers_over_joiners", "sold_share"]


def check_rules(price_rule, plan):
    """Stops the run unless price_rule is floor or tender and plan is planned, one or equilibrium, and unless the equilibrium plan comes with the floor."""
    if price_rule not in ["floor", "tender"]:
        raise ValueError(f"price_rule must be floor or tender, not {price_rule!r}")
    if plan not in ["planned", "one", "equilibrium"]:
        raise ValueError(f"plan must be planned, one or equilibrium, not {plan!r}")
    if plan == "equilibrium" and price_rule == "tender":
        raise ValueError("the equilibrium plan needs the floor, since k*_j is defined with it, not the tender")


def make_tender_floor(demand, floor_points):
    """The floor a tender clears at, one value per firm: all points bid where anyone bids and they fall short of the floor, else the floor itself."""
    return np.where(demand > 0, np.minimum(floor_points, demand), floor_points)


def run_design(world, settings, price_rule, plan):
    """The design on the world by name, under the price rule and the plan given: the payout, round 2, the settlement and what everyone ends with (w_i and w^lambda_i)."""
    check_rules(price_rule, plan)
    # points: each person's points at issue (B_i)
    points = world["points"]
    # firm_id: the firm of each person, 0 for no firm
    firm_id = world["firm_id"]
    # first_price: each firm's first price (p0_j)
    first_price = world["first_price"]
    # total_points: all points issued (V)
    total_points = world["total_points"]
    # n_firms: firms in the pool
    n_firms = settings["n_firms"]
    check_split(settings["cash_block"], settings["worker_block"], settings["public_block"], settings["fund_block"])
    check_lock(settings["locked_share"], settings["fund_block"])
    # total_cash_paid: all cash round 1 raised (sum of P_j)
    total_cash_paid = world["cash_paid"].sum()
    # cash_split: the cash paid out to citizens and the tax
    cash_split = split_cash(total_cash_paid, settings["payout_share"])
    # payout_per_point: cash paid out per point issued (m0)
    payout_per_point = make_payout_per_point(cash_split["total_payout"], total_points)
    # cash_after_round1: each person's payout (M_i)
    cash_after_round1 = make_payouts(points, payout_per_point)
    # point_split: each person's locked and usable points
    point_split = split_points(points, settings["cash_block"], settings["locked_share"])
    # point_value: round 1's price per point (q*)
    point_value = make_point_value(total_cash_paid, settings["cash_block"], total_points)
    # worker_draws: every random number of round 2
    worker_draws = draw_worker_auction(settings["seed"], world["n_insiders"])
    # joins: 1 for each worker who joins round 2 (I_i)
    joins = make_joins(worker_draws["join_coin"], settings["join_chance"], firm_id)
    # worker_value: each joiner's value of their firm (theta_i)
    worker_value = make_worker_values(worker_draws["z_worker"], joins, firm_id, settings["sigma_worker"])
    # floor_points: the usable points of each firm's workers (V^U_j)
    floor_points = firm_totals(point_split["usable_points"], firm_id, n_firms)
    # floor_value_per_point: what a usable point buys at each firm's floor price (v_j)
    floor_value_per_point = make_floor_values(first_price, settings["worker_block"], floor_points)
    # top_up_ratio: points a buyer adds per usable point (mu)
    top_up_ratio = make_top_up_ratio(settings["payout_share"], settings["cash_block"], settings["locked_share"])
    # planned_crowding: the crowding each worker plans for: k hat by the design's rule, 1 with no crowding, or their own firm's k*_j
    if plan == "planned":
        planned_crowding = make_planned_crowding(settings["join_chance"], top_up_ratio, settings["exchange_round2"])
    elif plan == "one":
        planned_crowding = 1.0
    else:
        # equilibrium_crowding: the highest crowding each firm's bids support when its joiners plan for it (k*_j)
        equilibrium_crowding = find_equilibrium_crowding(worker_value, floor_value_per_point, firm_id,
                                                         cash_after_round1, point_value, settings["cash_value"],
                                                         settings["exchange_round2"], joins,
                                                         point_split["usable_points"], floor_points, n_firms,
                                                         settings["equilibrium_halvings"])
        # Each person plans for their own firm's k*_j; firm ids start at 1, so index 0 is a placeholder for outsiders, who never buy
        planned_crowding = np.concatenate([[1.0], equilibrium_crowding])[firm_id]
    # points_bought: points each person buys on the exchange (e_i)
    points_bought = make_points_bought(worker_value, floor_value_per_point, firm_id, cash_after_round1, point_value,
                                       settings["cash_value"], planned_crowding, settings["exchange_round2"])
    # points_bid: points each person bids in round 2 (b_i)
    points_bid = make_points_bid(joins, point_split["usable_points"], points_bought)
    # demand: all points bid in each firm (D_j)
    demand = firm_totals(points_bid, firm_id, n_firms)
    # clearing: each firm's worker price, crowding and unsold share; a tender clears at the points bid wherever they fall short of the floor
    if price_rule == "floor":
        clearing = clear_worker_auction(demand, floor_points, settings["worker_block"])
    else:
        clearing = clear_worker_auction(demand, make_tender_floor(demand, floor_points), settings["worker_block"])
    # fund_share: the fund's share of each firm after round 2 (F_j)
    fund_share = add_to_fund(settings["fund_block"], clearing["unsold_round2"])
    # shares: each person's share of their own firm (x_i)
    shares = make_worker_shares(points_bid, clearing["worker_price"], firm_id)
    # ledger: usable points and cash held after round 2
    ledger = make_ledger_round2(joins, point_split["usable_points"], points_bought, cash_after_round1)
    # settlement: the share sold, the fund points and the cash after the settlement
    settlement = settle_exchange(points_bought, point_split["locked_points"], ledger["points_after_round2"],
                                 ledger["cash_after_round2"], point_value)
    # fund_point_value: the value of one fund point (h)
    fund_point_value = make_fund_point_value(fund_share, first_price, settlement["fund_points"].sum())
    # wealth: each person's holdings at first prices, cash at face and at cash_value
    wealth = make_wealth(settlement["cash_after_settlement"], shares, first_price, firm_id, settlement["fund_points"],
                         fund_point_value, settings["cash_value"])
    return {"cash": settlement["cash_after_settlement"], "shares": shares, "fund_points": settlement["fund_points"],
            "fund_point_value": fund_point_value, "point_value": point_value, "sold_share": settlement["sold_share"],
            "wealth_at_face": wealth["wealth_at_face"], "wealth_at_cash_value": wealth["wealth_at_cash_value"],
            "shares_value": wealth["shares_value"], "fund_value": wealth["fund_value"], "joins": joins,
            "points_bought": points_bought, "demand": demand, "worker_price": clearing["worker_price"],
            "unsold": clearing["unsold_round2"], "fund_share": fund_share, "tax": cash_split["tax"],
            "total_payout": cash_split["total_payout"], "total_cash_paid": total_cash_paid}


def measure_scenario(world, design, settings):
    """The design's row of measures by name: measure_design's 37, the Gini added, the price over book, the workers' share of points and the measures only the design has."""
    # measured: the design's 37 measures and its group table
    measured = measure_design(world, design, settings)
    # measures: the 37 measures by name
    measures = measured["measures"]
    # group_table: each group's holdings and value per point
    group_table = measured["group_table"]
    # workers_points_share: the workers' share of all points (psi)
    workers_points_share = make_workers_points_share(world["points"], world["firm_id"])
    # no_gift_block: the share of every firm the workers' usable points are worth at point_value
    no_gift_block = make_no_gift_block(settings["cash_block"], settings["locked_share"], workers_points_share)
    return {**measures,
            "gini_added_at_face": measures["gini_wealth_at_face"] - measures["gini_points"],
            "price_over_book": divide_or_nan(world["cash_paid"].sum(), world["reserve"].sum()),
            "workers_points_share": workers_points_share,
            "worker_deal": make_worker_deal(settings["worker_block"], no_gift_block),
            "worker_blocks_sold_share": 1 - design["unsold"].sum() / (settings["n_firms"] * settings["worker_block"]),
            "joiners_value_per_point_at_face": group_table.loc["joiners", "value_per_point_at_face"],
            "joiners_value_per_point_at_cash_value": group_table.loc["joiners", "value_per_point_at_cash_value"],
            "buyers_over_joiners": divide_or_nan((design["points_bought"] > 0).sum(), (design["joins"] == 1).sum()),
            "sold_share": design["sold_share"]}


def measure_russia(world, result, settings):
    """A Russian run's row of measures by name, the design's names in the design's order: measure_program's 37, the three both systems share, and the design's own as nan."""
    # measures: the 37 measures by name
    measures = measure_program(world, result, settings)["measures"]
    # row: the 37 measures, then the Gini added, the price over book and the workers' share of points
    row = {**measures,
           "gini_added_at_face": measures["gini_wealth_at_face"] - measures["gini_points"],
           "price_over_book": divide_or_nan(world["cash_paid"].sum(), world["reserve"].sum()),
           "workers_points_share": make_workers_points_share(world["points"], world["firm_id"])}
    # The measures only the design has do not exist in a Russian run
    for name in DESIGN_MEASURES:
        row[name] = np.nan
    return row


def run_scenario(case, seed, program):
    """The rows of one scenario on one seed, one dict per system: the design's, then Russia's as designed and as it turned out when the case runs Russia."""
    # settings: the case's settings, drawn with this seed
    settings = {**case["settings"], "seed": seed}
    # world: the people, firms and first prices
    world = replay_world(settings)
    # design: the design on the world, under the case's rules
    design = run_design(world, settings, case["price_rule"], case["plan"])
    # measured: each system's measures, in the order of SYSTEMS
    measured = {"design": measure_scenario(world, design, settings)}
    if case["with_russia"]:
        # draws: the voucher program's coins
        draws = draw_voucher_program(settings["seed"], settings["n_people"])
        # russia_as_designed: the Russian program with the rules as given
        russia_as_designed = run_program(world, draws, program, settings["cash_value"])
        # russia_as_it_turned_out: the same with company money buying turned_out_insider_buy_share of the sold points
        russia_as_it_turned_out = run_program(world, draws,
                                              {**program, "insider_buy_share": program["turned_out_insider_buy_share"]},
                                              settings["cash_value"])
        measured["russia_as_designed"] = measure_russia(world, russia_as_designed, settings)
        measured["russia_as_it_turned_out"] = measure_russia(world, russia_as_it_turned_out, settings)
    # rows: one row per system: the case's names and rules, the system, every setting and the measures
    rows = []
    for system, measures in measured.items():
        rows.append({"group": case["group"], "scenario": case["scenario"], "price_rule": case["price_rule"],
                     "plan": case["plan"], "system": system, **settings, **measures})
    return rows


def run_cases(cases, n_seeds, program):
    """One table of every case on seeds 1 to n_seeds: cases in the order given, seeds rising within a case, systems in SYSTEMS order within a seed."""
    if isinstance(n_seeds, bool) or not isinstance(n_seeds, int) or n_seeds < 1:
        raise ValueError(f"n_seeds must be a whole number of at least 1, not {n_seeds}")
    # names: the scenario name of every case, in order
    names = [case["scenario"] for case in cases]
    if len(set(names)) != len(names):
        raise ValueError(f"every scenario needs a name of its own, not {names}")
    # rows: every case's rows, seed by seed
    rows = []
    for case in cases:
        for seed in range(1, n_seeds + 1):
            rows = rows + run_scenario(case, seed, program)
    return pd.DataFrame(rows)


def average_over_seeds(rows, measures):
    """One row per scenario and system, in the order they first appear: scenario, system, then the mean over the seeds of each measure."""
    return rows.groupby(["scenario", "system"], sort=False)[measures].mean().reset_index()


def lowest_over_seeds(rows, measures):
    """One row per scenario and system, in the order they first appear: scenario, system, then the lowest seed's value of each measure."""
    return rows.groupby(["scenario", "system"], sort=False)[measures].min().reset_index()


def highest_over_seeds(rows, measures):
    """One row per scenario and system, in the order they first appear: scenario, system, then the highest seed's value of each measure."""
    return rows.groupby(["scenario", "system"], sort=False)[measures].max().reset_index()
