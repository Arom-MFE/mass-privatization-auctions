"""Checks a saved run against every rule and identity of the simulation, recomputed from its seven files; changes nothing. From the repo: venv/bin/python check_run.py runs/run_01"""

import sys
from pathlib import Path

import numpy as np

from sim.files import load_run
from sim.worker_auction import (firm_totals, make_points_bid, clear_worker_auction, make_worker_shares,
                                make_top_up_ratio)
from sim.worker_equilibrium import (make_crowding_grid, make_demand_at, make_demand_curves, make_demand_curves_all,
                                    find_equilibrium_crowding, compare_with_equilibrium, make_net_value, make_plan_curve)
from sim.outcomes import (make_fund_point_value, make_wealth, make_groups, make_group_table, make_transfer, make_gini,
                          make_top_group, make_top_share, make_lorenz_curve, check_owners, make_firm_results,
                          make_wealth_results, divide_or_nan)
from sim.sizes import (make_workers_points_share, make_no_gift_block, make_worker_deal, make_turnout_floor,
                       make_buying_needed, make_fill_shares, make_demand_over_floor, make_max_sold_share,
                       make_frontier)

# How close two floats must be to agree; rounding sits far below, and these, with the 1e-9 step of check 30, are the only numbers typed in
RELATIVE_TOLERANCE = 1e-9
ABSOLUTE_TOLERANCE = 1e-9

# OUTCOME_NAMES: the 44 results of make_firm_results and make_wealth_results, in their order; check 50 looks for them in the saved results
OUTCOME_NAMES = ["priced_firms_share", "min_price_over_book", "max_price_over_book", "price_over_book",
                 "state_share_of_top_value", "total_winners_surplus", "worker_blocks_sold_share",
                 "median_worker_price_share", "min_worker_price_share", "max_worker_price_share", "worker_price_share",
                 "fund_point_value", "avg_value_per_point_at_face", "avg_value_per_point_at_cash_value",
                 "passive_value_per_point_at_face", "passive_value_per_point_at_cash_value",
                 "joiners_value_per_point_at_face", "joiners_value_per_point_at_cash_value",
                 "joiners_not_buying_value_per_point_at_face", "joiners_not_buying_value_per_point_at_cash_value",
                 "buyers_value_per_point_at_face", "buyers_value_per_point_at_cash_value",
                 "passive_value_spread_at_face", "passive_value_spread_at_cash_value", "joiners_premium_at_face",
                 "joiners_premium_at_cash_value", "transfer_to_joiners_at_face", "transfer_to_joiners_at_cash_value",
                 "transfer_share_of_passive_at_face", "transfer_share_of_passive_at_cash_value", "avg_cash_per_person",
                 "sell_over_hold_at_face", "sell_over_hold_at_cash_value", "gini_points", "gini_wealth_at_face",
                 "gini_wealth_at_cash_value", "gini_points_passive", "gini_wealth_passive_at_face",
                 "gini_wealth_passive_at_cash_value", "top_share_points", "top_share_wealth_at_face",
                 "top_share_wealth_at_cash_value", "joiners_share_of_top_at_face", "joiners_share_of_top_at_cash_value"]

# SIZE_NAMES: the 10 results of the sizes cells, in their order; checks 51 to 53 look for them in the saved results
SIZE_NAMES = ["workers_points_share", "no_gift_block", "worker_deal", "turnout_floor", "buying_needed", "max_sold_share",
              "workers_value_per_point_at_face", "workers_value_per_point_at_cash_value",
              "workers_over_outsiders_at_face", "workers_over_outsiders_at_cash_value"]
# SIZE_COLUMNS: the 2 firm columns of the sizes cells; checks 51 to 53 look for them in the firms file
SIZE_COLUMNS = ["joiners_points_share_round2", "buyers_points_share_round2"]


def agree(seen, expected):
    """True when two numbers or arrays agree within RELATIVE_TOLERANCE and ABSOLUTE_TOLERANCE, nan agreeing with nan."""
    # seen_array: what the run saved, as floats
    seen_array = np.asarray(seen, dtype=float)
    # expected_array: what the rule gives, as floats
    expected_array = np.asarray(expected, dtype=float)
    # Arrays of different shapes never agree; a single number is compared with every value
    if seen_array.ndim > 0 and expected_array.ndim > 0 and seen_array.shape != expected_array.shape:
        return False
    return bool(np.allclose(seen_array, expected_array, rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE, equal_nan=True))


def largest_gap(seen, expected):
    """One line naming the largest gap between seen and expected, the row it is in and both values there; rows count from 1, so for people and firms the row is the id."""
    # seen_array: what the run saved, as floats, at least one value
    seen_array = np.atleast_1d(np.asarray(seen, dtype=float))
    # expected_array: what the rule gives, as floats; a single number is compared with every value
    expected_array = np.atleast_1d(np.asarray(expected, dtype=float))
    if len(expected_array) == 1:
        expected_array = np.full(len(seen_array), expected_array[0])
    if len(seen_array) != len(expected_array):
        return f"{len(seen_array)} values against {len(expected_array)}"
    if len(seen_array) == 0:
        return "no values"
    if len(seen_array) == 1:
        return f"seen {seen_array[0]:.10g}, expected {expected_array[0]:.10g}"
    # both_nan: True where both are nan, which agree
    both_nan = np.isnan(seen_array) & np.isnan(expected_array)
    # gaps: the absolute gap in each row, 0 where both are nan and infinite where only one is
    gaps = np.where(both_nan, 0.0, np.abs(seen_array - expected_array))
    gaps = np.where(np.isnan(gaps), np.inf, gaps)
    # row: the position of the largest gap
    row = int(np.argmax(gaps))
    return f"largest gap {gaps[row]:.3g} at row {row + 1} (seen {seen_array[row]:.10g}, expected {expected_array[row]:.10g})"


def compare(label, seen, expected):
    """One part of a check: its label, whether seen and expected agree, and the largest gap between them."""
    return (label, agree(seen, expected), f"{label}: {largest_gap(seen, expected)}")


def exact(label, holds):
    """One part of a check that holds exactly or not at all: its label, whether it holds, and a detail naming it."""
    return (label, bool(holds), f"{label}: does not hold")


def report(section, name, holds, detail):
    """One row of the report: PASS or FAIL, the section, the check's name and, for a failing check, what differed."""
    if holds:
        return ("PASS", section, name, detail)
    return ("FAIL", section, name, detail)


def skipped(section, name, why):
    """One row of the report for a check that cannot run on this run: SKIP, the section, the check's name and why."""
    return ("SKIP", section, name, why)


def combine(section, name, parts):
    """One row for a check of several parts: PASS when every part holds, else FAIL naming each part that does not."""
    # failed: the detail of each part that does not hold
    failed = [detail for label, holds, detail in parts if not holds]
    return report(section, name, len(failed) == 0, "; ".join(failed))


def make_derived(run):
    """What several checks share, worked out once from the run: floors, each person's firm values, the groups, held points, k*_j, the fund point value and wealth."""
    # people: the run's people table
    people = run["people"]
    # firms: the run's firms table
    firms = run["firms"]
    # settings: the run's settings by name
    settings = run["settings"]
    # results: the run's single results by name
    results = run["results"]
    # firm_id: the firm of each person, 0 for no firm
    firm_id = people["firm_id"].to_numpy()
    # n_firms: firms in the pool
    n_firms = settings["n_firms"]
    # floor_points: the usable points of each firm's workers, joiners or not (V^U_j)
    floor_points = firm_totals(people["usable_points"].to_numpy(), firm_id, n_firms)
    # own_floor_value: the floor value per point of each person's firm; index 0 is a placeholder for outsiders, who never buy
    own_floor_value = np.concatenate([[0.0], firms["floor_value_per_point"].to_numpy()])[firm_id]
    # own_crowding: the crowding of each person's firm; index 0 is a placeholder for outsiders
    own_crowding = np.concatenate([[1.0], firms["crowding"].to_numpy()])[firm_id]
    # groups: the measure groups of sim/outcomes.py
    groups = make_groups(firm_id, people["joins_round2"].to_numpy(), people["points_bought_round2"].to_numpy())
    # held_points: every point each person held when round 2 closed, locked and usable (u0_i)
    held_points = people["locked_points"].to_numpy() + people["points_after_round2"].to_numpy()
    # sellers: True for everyone who bought no points in round 2
    sellers = people["points_bought_round2"].to_numpy() == 0
    # equilibrium_crowding: each firm's k*_j found again from the saved columns
    equilibrium_crowding = find_equilibrium_crowding(people["worker_value"].to_numpy(),
                                                     firms["floor_value_per_point"].to_numpy(), firm_id,
                                                     people["cash_after_round1"].to_numpy(), results["point_value"],
                                                     settings["cash_value"], settings["exchange_round2"],
                                                     people["joins_round2"].to_numpy(), people["usable_points"].to_numpy(),
                                                     floor_points, n_firms, settings["equilibrium_halvings"])
    # worker_shares_held: the shares of each firm its workers hold after round 2 (X_j)
    worker_shares_held = firm_totals(people["shares_round2"].to_numpy(), firm_id, n_firms)
    # fund_share: each firm's fund share after round 2 (F_j)
    fund_share = firms["fund_share_after_round2"].to_numpy()
    # first_price: each firm's first price (p0_j)
    first_price = firms["first_price"].to_numpy()
    # fund_point_value: the value of a fund point by sim/outcomes.py, from the saved total as the notebook passes it (h)
    fund_point_value = make_fund_point_value(fund_share, first_price, results["total_fund_points"])
    # fund_points: each person's points in the fund after the settlement (u_i)
    fund_points = people["fund_points"].to_numpy()
    # own_fund_point_value: the same by this script, the fund at first prices over all fund points; 0 when nobody holds one
    if fund_points.sum() == 0:
        own_fund_point_value = 0.0
    else:
        own_fund_point_value = (fund_share * first_price).sum() / fund_points.sum()
    # own_first_price: the first price of each person's firm; index 0 is a placeholder for outsiders, who hold no shares
    own_first_price = np.concatenate([[0.0], first_price])[firm_id]
    # cash: each person's cash after the settlement (m_i)
    cash = people["cash_after_settlement"].to_numpy()
    # shares: each person's shares of their own firm (x_i)
    shares = people["shares_round2"].to_numpy()
    # wealth_at_face: cash at face, shares and fund points at first prices, by this script (w_i)
    wealth_at_face = cash + shares * own_first_price + fund_points * own_fund_point_value
    # wealth_at_cash_value: the same with cash at cash_value (w^lambda_i)
    wealth_at_cash_value = settings["cash_value"] * cash + shares * own_first_price + fund_points * own_fund_point_value
    return {"floor_points": floor_points, "own_floor_value": own_floor_value, "own_crowding": own_crowding,
            "groups": groups, "held_points": held_points, "sellers": sellers, "equilibrium_crowding": equilibrium_crowding,
            "worker_shares_held": worker_shares_held, "fund_point_value": fund_point_value,
            "own_fund_point_value": own_fund_point_value, "wealth_at_face": wealth_at_face,
            "wealth_at_cash_value": wealth_at_cash_value}


def check_world(run, derived):
    """Rows of the world checks: ids, points, insiders, headcounts and worker points."""
    # people: the run's people table
    people = run["people"]
    # firms: the run's firms table
    firms = run["firms"]
    # settings: the run's settings by name
    settings = run["settings"]
    # results: the run's single results by name
    results = run["results"]
    # firm_id: the firm of each person, 0 for no firm
    firm_id = people["firm_id"].to_numpy()
    # points: each person's points at issue (B_i)
    points = people["points"].to_numpy()
    # insider: each person's insider dummy
    insider = people["insider"].to_numpy()
    # headcount: each firm's workers (L_j)
    headcount = firms["headcount"].to_numpy()
    # n_people: people in the economy
    n_people = settings["n_people"]
    # n_firms: firms in the pool
    n_firms = settings["n_firms"]
    # people_by_firm: the people of each firm, in firm_id order; bin 0 counts the outsiders and is dropped
    people_by_firm = np.bincount(firm_id, minlength=n_firms + 1)[1:]
    # rows: one row per check of this section
    rows = []
    # 1. ids
    rows.append(combine("world", "ids", [
        exact("person_id is 1 to n_people in order", np.array_equal(people["person_id"].to_numpy(), np.arange(1, n_people + 1))),
        exact("every firm_id is between 0 and n_firms", np.all((firm_id >= 0) & (firm_id <= n_firms))),
        exact("the firms' firm_id is 1 to n_firms in order", np.array_equal(firms["firm_id"].to_numpy(), np.arange(1, n_firms + 1)))]))
    # 2. points
    rows.append(combine("world", "points", [
        exact("every points value is above 0", np.all(points > 0)),
        compare("total_points", results["total_points"], points.sum())]))
    # 3. insiders
    rows.append(combine("world", "insiders", [
        exact("insider is 1 exactly where firm_id > 0", np.array_equal(insider, (firm_id > 0).astype(int))),
        exact("n_insiders equals the number of insiders", results["n_insiders"] == insider.sum()),
        exact("n_insiders equals int(round(insider_share * n_people))",
              results["n_insiders"] == int(round(settings["insider_share"] * n_people)))]))
    # 4. headcounts
    rows.append(combine("world", "headcounts", [
        exact("headcount equals the number of people in each firm", np.array_equal(headcount, people_by_firm)),
        exact("the headcounts add up to n_insiders", headcount.sum() == results["n_insiders"])]))
    # 5. worker points
    rows.append(combine("world", "worker points", [
        compare("worker_points", firms["worker_points"].to_numpy(), firm_totals(points, firm_id, n_firms))]))
    return rows


def check_round1(run, derived):
    """Rows of the round 1 checks: reserves, investors, values, ranks, the price paid, first prices and totals."""
    # firms: the run's firms table
    firms = run["firms"]
    # bids: the run's round 1 bids table
    bids = run["bids"]
    # settings: the run's settings by name
    settings = run["settings"]
    # results: the run's single results by name
    results = run["results"]
    # n_firms: firms in the pool
    n_firms = settings["n_firms"]
    # cash_block: the share of every firm sold in round 1 (a)
    cash_block = settings["cash_block"]
    # reserve: each firm's reserve (a K_j)
    reserve = firms["reserve"].to_numpy()
    # cash_paid: the cash each winner paid (P_j)
    cash_paid = firms["cash_paid"].to_numpy()
    # top_value: each winner's value (v_(1))
    top_value = firms["top_value"].to_numpy()
    # first_price: each firm's first price (p0_j)
    first_price = firms["first_price"].to_numpy()
    # bid_firm: the firm of each bid
    bid_firm = bids["firm_id"].to_numpy()
    # value: each investor's value (v_b)
    value = bids["value"].to_numpy()
    # rank: each bid's rank in its firm
    rank = bids["rank"].to_numpy()
    # ranks_in_order: True while every firm checked so far has ranks 1 to n_j
    ranks_in_order = True
    # values_never_rise: True while every firm checked so far has values that never rise with rank
    values_never_rise = True
    # rank_one_value: the value ranked 1 in each firm, in firm_id order
    rank_one_value = np.full(n_firms, np.nan)
    # second_value: the value ranked 2 in each firm, the reserve for a lone investor
    second_value = reserve.copy()
    # Each firm's bids in rank order; firm j sits at position j - 1
    for j in range(1, n_firms + 1):
        # in_firm: True for the bids of firm j
        in_firm = bid_firm == j
        if in_firm.sum() == 0:
            ranks_in_order = False
            continue
        # by_rank: firm j's bids from rank 1 up
        by_rank = np.argsort(rank[in_firm], kind="stable")
        # firm_ranks: firm j's ranks in rank order
        firm_ranks = rank[in_firm][by_rank]
        # firm_values: firm j's values in rank order
        firm_values = value[in_firm][by_rank]
        ranks_in_order = ranks_in_order and np.array_equal(firm_ranks, np.arange(1, in_firm.sum() + 1))
        values_never_rise = values_never_rise and bool(np.all(np.diff(firm_values) <= 0))
        rank_one_value[j - 1] = firm_values[0]
        if len(firm_values) > 1:
            second_value[j - 1] = firm_values[1]
    # rows: one row per check of this section
    rows = []
    # 6. reserves
    rows.append(combine("round 1", "reserves", [
        compare("reserve", reserve, cash_block * firms["book_value"].to_numpy())]))
    # 7. investors
    rows.append(combine("round 1", "investors", [
        exact("each firm's number of bids rows equals n_investors",
              np.array_equal(np.bincount(bid_firm, minlength=n_firms + 1)[1:], firms["n_investors"].to_numpy()))]))
    # 8. values at least the reserve; firm j's reserve sits at position j - 1
    rows.append(combine("round 1", "values at least the reserve", [
        exact("every bid's value is at least its firm's reserve", np.all(value >= reserve[bid_firm - 1]))]))
    # 9. ranks and top values
    rows.append(combine("round 1", "ranks and top values", [
        exact("the ranks of each firm are 1 to n_j", ranks_in_order),
        exact("the values never rise with rank", values_never_rise),
        compare("top_value against the rank 1 value", top_value, rank_one_value)]))
    # 10. price paid
    rows.append(combine("round 1", "price paid", [
        compare("cash_paid against the rank 2 value or the reserve", cash_paid, second_value),
        exact("reserve <= cash_paid <= top_value", np.all((reserve <= cash_paid) & (cash_paid <= top_value)))]))
    # 11. first prices
    rows.append(combine("round 1", "first prices", [compare("first_price", first_price, cash_paid / cash_block)]))
    # 12. totals
    rows.append(combine("round 1", "totals", [
        compare("total_cash_paid", results["total_cash_paid"], cash_paid.sum()),
        compare("total_first_price", results["total_first_price"], first_price.sum())]))
    return rows


def check_payout_and_exchange(run, derived):
    """Rows of the payout and exchange checks: the split, the payout per point, the lock, the split of points and the value of a point."""
    # people: the run's people table
    people = run["people"]
    # settings: the run's settings by name
    settings = run["settings"]
    # results: the run's single results by name
    results = run["results"]
    # points: each person's points at issue (B_i)
    points = people["points"].to_numpy()
    # locked_points: each person's points locked in the fund (phi B_i)
    locked_points = people["locked_points"].to_numpy()
    # usable_points: each person's points usable in round 2 ((1 - a - phi) B_i)
    usable_points = people["usable_points"].to_numpy()
    # rows: one row per check of this section
    rows = []
    # 13. split
    rows.append(combine("payout and exchange", "split", [
        compare("total_payout", results["total_payout"], settings["payout_share"] * results["total_cash_paid"]),
        compare("tax + total_payout", results["tax"] + results["total_payout"], results["total_cash_paid"])]))
    # 14. per point
    rows.append(combine("payout and exchange", "per point", [
        compare("payout_per_point", results["payout_per_point"], results["total_payout"] / results["total_points"]),
        compare("cash_after_round1", people["cash_after_round1"].to_numpy(), results["payout_per_point"] * points)]))
    # 15. lock
    rows.append(combine("payout and exchange", "lock", [
        compare("locked_points", locked_points, settings["locked_share"] * points),
        compare("total_locked_points", results["total_locked_points"], locked_points.sum())]))
    # 16. split of points
    rows.append(combine("payout and exchange", "split of points", [
        compare("cash_block * points + locked_points + usable_points",
                settings["cash_block"] * points + locked_points + usable_points, points)]))
    # 17. value of a point
    rows.append(combine("payout and exchange", "value of a point", [
        compare("point_value from round 1's cash", results["point_value"],
                results["total_cash_paid"] / (settings["cash_block"] * results["total_points"])),
        compare("point_value from the first prices", results["point_value"],
                results["total_first_price"] / results["total_points"])]))
    return rows


def check_round2(run, derived):
    """Rows of the round 2 checks: joiners, values, the plan, floors, the buy rule, bids, clearing, shares, the ledger and mistakes."""
    # people: the run's people table
    people = run["people"]
    # firms: the run's firms table
    firms = run["firms"]
    # settings: the run's settings by name
    settings = run["settings"]
    # results: the run's single results by name
    results = run["results"]
    # firm_id: the firm of each person, 0 for no firm
    firm_id = people["firm_id"].to_numpy()
    # n_firms: firms in the pool
    n_firms = settings["n_firms"]
    # worker_block: the share of every firm sold to its workers (w)
    worker_block = settings["worker_block"]
    # cash_value: the value of one unit of cash (lambda bar)
    cash_value = settings["cash_value"]
    # exchange_round2: True when the exchange is open in round 2
    exchange_round2 = settings["exchange_round2"]
    # point_value: the value of a point (q*)
    point_value = results["point_value"]
    # planned_crowding: the crowding every worker plans for (k hat)
    planned_crowding = results["planned_crowding"]
    # joins: each person's join dummy (I_i)
    joins = people["joins_round2"].to_numpy()
    # worker_value: each joiner's value of their firm (theta_i)
    worker_value = people["worker_value"].to_numpy()
    # usable_points: each person's usable points
    usable_points = people["usable_points"].to_numpy()
    # cash_after_round1: each person's payout (M_i)
    cash_after_round1 = people["cash_after_round1"].to_numpy()
    # points_bought: each person's points bought in round 2 (e_i)
    points_bought = people["points_bought_round2"].to_numpy()
    # points_bid: each person's points bid in round 2 (b_i)
    points_bid = people["points_bid_round2"].to_numpy()
    # shares: each person's shares of their own firm (x_i)
    shares = people["shares_round2"].to_numpy()
    # demand: each firm's points bid (D_j)
    demand = firms["demand_round2"].to_numpy()
    # worker_price: each firm's round 2 price in points (pi^W_j)
    worker_price = firms["worker_price"].to_numpy()
    # crowding: each firm's crowding (k_j)
    crowding = firms["crowding"].to_numpy()
    # unsold: each firm's share the worker block left unsold (u^W_j)
    unsold = firms["unsold_round2"].to_numpy()
    # floor_points: each firm's floor (V^U_j)
    floor_points = derived["floor_points"]
    # own_floor_value: the floor value per point of each person's firm
    own_floor_value = derived["own_floor_value"]
    # own_crowding: the crowding of each person's firm
    own_crowding = derived["own_crowding"]
    # buys: True for each person the buy rule makes buy, its products in its order, while the exchange is open
    buys = (worker_value * own_floor_value >= cash_value * planned_crowding * point_value) & exchange_round2
    # decided_to_buy: True for each person whose decision shows in the run: a buyer with no cash buys 0 points
    decided_to_buy = buys & (cash_after_round1 > 0)
    # ratio: all points bid over the floor, 0 where floor_points is 0
    ratio = np.divide(demand, floor_points, out=np.zeros(n_firms), where=floor_points > 0)
    # top: the floor or all points bid, whichever is larger
    top = np.maximum(floor_points, demand)
    # bidders: True for each person who bid points
    bidders = points_bid > 0
    # own_worker_price: the worker price of each person's firm; index 0 is a placeholder for outsiders, who never bid
    own_worker_price = np.concatenate([[np.nan], worker_price])[firm_id]
    # own_floor_points: the floor of each person's firm; index 0 is a placeholder for outsiders
    own_floor_points = np.concatenate([[0.0], floor_points])[firm_id]
    # expected_shares: each bidder's points bid over their firm's worker price, 0 for everyone else
    expected_shares = np.zeros(len(points_bid))
    expected_shares[bidders] = points_bid[bidders] / own_worker_price[bidders]
    # expected_crowding: the planned crowding by its rule; a closed exchange plans for crowding 1
    if exchange_round2:
        expected_crowding = max(1.0, settings["join_chance"] * (1 + results["top_up_ratio"]))
    else:
        expected_crowding = 1.0
    # rows: one row per check of this section
    rows = []
    # 18. joiners
    rows.append(combine("round 2", "joiners", [
        exact("joins_round2 is 0 or 1", np.all((joins == 0) | (joins == 1))),
        exact("no outsider joins", np.all(joins[firm_id == 0] == 0)),
        exact("n_joiners_round2 equals the joiners", results["n_joiners_round2"] == joins.sum())]))
    # 19. worker values
    rows.append(combine("round 2", "worker values", [
        exact("worker_value is above 0 for every joiner", np.all(worker_value[joins == 1] > 0)),
        exact("worker_value is exactly 0 for everyone else", np.all(worker_value[joins != 1] == 0))]))
    # 20. plan
    rows.append(combine("round 2", "plan", [
        compare("top_up_ratio", results["top_up_ratio"],
                settings["payout_share"] * settings["cash_block"] / (1 - settings["cash_block"] - settings["locked_share"])),
        compare("planned_crowding", planned_crowding, expected_crowding)]))
    # 21. floor values
    rows.append(combine("round 2", "floor values", [
        compare("floor_value_per_point", firms["floor_value_per_point"].to_numpy(),
                np.divide(worker_block * firms["first_price"].to_numpy(), floor_points, out=np.zeros(n_firms),
                          where=floor_points > 0))]))
    # 22. buy rule: the decisions exactly, the points bought like every other float, so it holds on any pandas
    rows.append(combine("round 2", "buy rule", [
        exact("the buy decisions follow the buy rule exactly", np.array_equal(points_bought > 0, decided_to_buy)),
        compare("points_bought_round2 against cash_after_round1 / point_value", points_bought,
                np.where(buys, cash_after_round1 / point_value, 0.0)),
        exact("n_buyers_round2 equals the buyers", results["n_buyers_round2"] == (points_bought > 0).sum()),
        compare("total_points_bought_round2", results["total_points_bought_round2"], points_bought.sum())]))
    # 23. bids
    rows.append(combine("round 2", "bids", [
        compare("points_bid_round2", points_bid, np.where(joins == 1, usable_points + points_bought, 0.0)),
        compare("demand_round2", demand, firm_totals(points_bid, firm_id, n_firms)),
        compare("total_demand_round2", results["total_demand_round2"], demand.sum())]))
    # 24. clearing
    rows.append(combine("round 2", "clearing", [
        compare("worker_price", worker_price, np.divide(top, worker_block, out=np.full(n_firms, np.nan), where=top > 0)),
        compare("crowding", crowding, np.maximum(1.0, ratio)),
        compare("unsold_round2", unsold, worker_block * (1 - np.minimum(1.0, ratio))),
        compare("fund_share_after_round2", firms["fund_share_after_round2"].to_numpy(), settings["fund_block"] + unsold)]))
    # 25. shares
    rows.append(combine("round 2", "shares", [
        compare("shares_round2", shares, expected_shares),
        compare("each firm's shares plus unsold_round2", firm_totals(shares, firm_id, n_firms) + unsold, worker_block),
        exact("no bidder's shares per point bid exceed worker_block / floor_points",
              np.all(shares[bidders] / points_bid[bidders]
                     <= worker_block / own_floor_points[bidders] * (1 + RELATIVE_TOLERANCE)))]))
    # 26. ledger
    rows.append(combine("round 2", "ledger", [
        compare("points_after_round2", people["points_after_round2"].to_numpy(), np.where(joins == 1, 0.0, usable_points)),
        compare("cash_after_round2", people["cash_after_round2"].to_numpy(),
                np.where(points_bought > 0, 0.0, cash_after_round1)),
        compare("cash after round 2 plus the cash the exchange holds",
                people["cash_after_round2"].to_numpy().sum() + point_value * results["total_points_bought_round2"],
                results["total_payout"])]))
    # 27. regret and missed, judged at each firm's final crowding
    rows.append(combine("round 2", "regret and missed", [
        exact("n_regret_round2 equals the buyers for whom buying did not pay",
              results["n_regret_round2"]
              == ((points_bought > 0) & (worker_value * own_floor_value < cash_value * own_crowding * point_value)).sum()),
        exact("n_missed_round2 equals the joiners with cash who did not buy although it paid",
              results["n_missed_round2"]
              == ((joins == 1) & (cash_after_round1 > 0) & (points_bought == 0) & exchange_round2
                  & (worker_value * own_floor_value >= cash_value * own_crowding * point_value)).sum())]))
    return rows


def check_benchmark_and_analysis(run, derived):
    """Rows of the benchmark and analysis checks, sim's own functions on the saved columns: curves, the equilibrium, the firm columns, gaps and the plan curve."""
    # people: the run's people table
    people = run["people"]
    # firms: the run's firms table
    firms = run["firms"]
    # settings: the run's settings by name
    settings = run["settings"]
    # results: the run's single results by name
    results = run["results"]
    # firm_id: the firm of each person, 0 for no firm
    firm_id = people["firm_id"].to_numpy()
    # n_firms: firms in the pool
    n_firms = settings["n_firms"]
    # worker_block: the share of every firm sold to its workers (w)
    worker_block = settings["worker_block"]
    # cash_value: the value of one unit of cash (lambda bar)
    cash_value = settings["cash_value"]
    # exchange_round2: True when the exchange is open in round 2
    exchange_round2 = settings["exchange_round2"]
    # point_value: the value of a point (q*)
    point_value = results["point_value"]
    # worker_value: each joiner's value of their firm (theta_i)
    worker_value = people["worker_value"].to_numpy()
    # floor_value: each firm's floor value per point (v_j)
    floor_value = firms["floor_value_per_point"].to_numpy()
    # cash: each person's payout (M_i)
    cash = people["cash_after_round1"].to_numpy()
    # joins: each person's join dummy (I_i)
    joins = people["joins_round2"].to_numpy()
    # usable_points: each person's usable points
    usable_points = people["usable_points"].to_numpy()
    # points_bought: each person's points bought in round 2 (e_i)
    points_bought = people["points_bought_round2"].to_numpy()
    # floor_points: each firm's floor (V^U_j)
    floor_points = derived["floor_points"]
    # equilibrium_crowding: the saved k*_j, which the notebook's analysis used
    equilibrium_crowding = firms["equilibrium_crowding_round2"].to_numpy()
    # rows: one row per check of this section
    rows = []
    # 28. demand curves
    # crowding_grid: the grid of the run's own settings and results
    crowding_grid = make_crowding_grid(results["top_up_ratio"], settings["curve_points"])
    # curves: every firm's demand curve made again
    curves = make_demand_curves(crowding_grid, worker_value, floor_value, firm_id, cash, point_value, cash_value,
                                exchange_round2, joins, usable_points, floor_points, worker_block, n_firms)
    # saved_curves: the saved demand curves
    saved_curves = run["demand_curves"]
    # same_shape: True when the saved curves have the shape and columns of the curves made again
    same_shape = curves.shape == saved_curves.shape and list(curves.columns) == list(saved_curves.columns)
    # parts: each part of this check
    parts = [exact("demand_curves has the same shape and columns", same_shape)]
    if same_shape:
        for column in curves.columns:
            parts.append(compare(f"demand_curves {column}", saved_curves[column].to_numpy(), curves[column].to_numpy()))
    # never_rise: True while every firm's saved curve checked so far never rises with crowding
    never_rise = True
    for j in range(1, n_firms + 1):
        # curve: firm j's saved curve, crowding rising
        curve = saved_curves[saved_curves["firm_id"] == j].sort_values("crowding", kind="stable")
        for column in ["points_bid", "buyers", "shares_wanted"]:
            never_rise = never_rise and bool(np.all(np.diff(curve[column].to_numpy()) <= 0))
    parts.append(exact("points_bid, buyers and shares_wanted never rise with crowding in any firm", never_rise))
    parts.append(compare("the distinct crowdings against the grid", np.unique(saved_curves["crowding"].to_numpy()),
                         crowding_grid))
    rows.append(combine("benchmark and analysis", "demand curves", parts))
    # 29. all firms together
    # curves_all: the all-firms curve made again from the saved demand curves
    curves_all = make_demand_curves_all(saved_curves, floor_points)
    # saved_all: the saved all-firms curve
    saved_all = run["demand_curves_all"]
    # same_shape: True when the saved curve has the shape and columns of the curve made again
    same_shape = curves_all.shape == saved_all.shape and list(curves_all.columns) == list(saved_all.columns)
    parts = [exact("demand_curves_all has the same shape and columns", same_shape)]
    if same_shape:
        for column in curves_all.columns:
            parts.append(compare(f"demand_curves_all {column}", saved_all[column].to_numpy(), curves_all[column].to_numpy()))
    rows.append(combine("benchmark and analysis", "all firms together", parts))
    # 30. equilibrium
    # bids_at_equilibrium: points bid and buyers in each firm when its joiners plan for its k*_j
    bids_at_equilibrium = make_demand_at(equilibrium_crowding, worker_value, floor_value, firm_id, cash, point_value,
                                         cash_value, exchange_round2, joins, usable_points, n_firms)
    # produced: the crowding those bids produce, at least 1 (K_j(k*_j))
    produced = np.maximum(1.0, np.divide(bids_at_equilibrium["demand"], floor_points, out=np.zeros(n_firms),
                                         where=floor_points > 0))
    # above: each k*_j plus the 1e-9 step, a crowding the bids must fall short of
    above = equilibrium_crowding + 1e-9
    # bids_above: points bid in each firm when its joiners plan for that crowding
    bids_above = make_demand_at(above, worker_value, floor_value, firm_id, cash, point_value, cash_value,
                                exchange_round2, joins, usable_points, n_firms)
    # produced_above: the crowding those bids produce
    produced_above = np.maximum(1.0, np.divide(bids_above["demand"], floor_points, out=np.zeros(n_firms),
                                               where=floor_points > 0))
    # equilibrium_unsold: the unsold share of each firm on the bids at k*_j
    equilibrium_unsold = clear_worker_auction(bids_at_equilibrium["demand"], floor_points, worker_block)["unsold_round2"]
    rows.append(combine("benchmark and analysis", "equilibrium", [
        compare("find_equilibrium_crowding against equilibrium_crowding_round2", equilibrium_crowding,
                derived["equilibrium_crowding"]),
        exact("the bids at k*_j produce a crowding of at least k*_j", np.all(produced >= equilibrium_crowding)),
        exact("the bids at k*_j + 1e-9 produce less than k*_j + 1e-9", np.all(produced_above < above)),
        exact("equilibrium_buyers_round2 equals make_demand_at's buyers",
              np.array_equal(firms["equilibrium_buyers_round2"].to_numpy(), bids_at_equilibrium["buyers"])),
        compare("equilibrium_unsold_round2", firms["equilibrium_unsold_round2"].to_numpy(), equilibrium_unsold),
        exact("n_buyers_equilibrium_round2 equals their sum",
              results["n_buyers_equilibrium_round2"] == firms["equilibrium_buyers_round2"].sum()),
        compare("total_unsold_equilibrium_round2", results["total_unsold_equilibrium_round2"],
                firms["equilibrium_unsold_round2"].to_numpy().sum())]))
    # 31. firm columns and results
    # comparison: the run's choices against the equilibrium, at the run's crowding and the saved k*_j
    comparison = compare_with_equilibrium(worker_value, floor_value, firm_id, cash, point_value, cash_value,
                                          exchange_round2, points_bought, firms["crowding"].to_numpy(),
                                          equilibrium_crowding)
    # net_value: each person's net value from round 2 in the run
    net_value = make_net_value(worker_value, firms["first_price"].to_numpy(), firm_id, people["shares_round2"].to_numpy(),
                               points_bought, point_value, cash_value)
    # equilibrium_points_bid: each joiner's usable points plus the points they buy in equilibrium (b*_i)
    equilibrium_points_bid = make_points_bid(joins, usable_points, comparison["equilibrium_points_bought"])
    # equilibrium_clearing: each firm's worker auction cleared on the equilibrium bids
    equilibrium_clearing = clear_worker_auction(firm_totals(equilibrium_points_bid, firm_id, n_firms), floor_points,
                                                worker_block)
    # equilibrium_shares: each joiner's share of their firm in equilibrium (x*_i)
    equilibrium_shares = make_worker_shares(equilibrium_points_bid, equilibrium_clearing["worker_price"], firm_id)
    # equilibrium_net_value: each person's net value from round 2 in equilibrium
    equilibrium_net_value = make_net_value(worker_value, firms["first_price"].to_numpy(), firm_id, equilibrium_shares,
                                           comparison["equilibrium_points_bought"], point_value, cash_value)
    # per_person: the per-person values behind each analysis firm column
    per_person = {"too_cautious_round2": comparison["too_cautious"], "too_eager_round2": comparison["too_eager"],
                  "value_lost_round2": comparison["value_lost"], "buyer_surplus_round2": comparison["buyer_surplus"],
                  "equilibrium_buyer_surplus_round2": comparison["equilibrium_buyer_surplus"],
                  "net_value_round2": net_value, "equilibrium_net_value_round2": equilibrium_net_value}
    # result_names: the saved result that adds up each analysis firm column
    result_names = {"too_cautious_round2": "n_too_cautious_round2", "too_eager_round2": "n_too_eager_round2",
                    "value_lost_round2": "total_value_lost_round2", "buyer_surplus_round2": "total_buyer_surplus_round2",
                    "equilibrium_buyer_surplus_round2": "total_equilibrium_buyer_surplus_round2",
                    "net_value_round2": "total_net_value_round2",
                    "equilibrium_net_value_round2": "total_equilibrium_net_value_round2"}
    parts = []
    for column in per_person:
        parts.append(compare(column, firms[column].to_numpy(), firm_totals(per_person[column], firm_id, n_firms)))
        parts.append(compare(result_names[column], results[result_names[column]], firms[column].to_numpy().sum()))
    # run_buyers: the run's buyers in each firm, in firm_id order
    run_buyers = firm_totals((points_bought > 0).astype(int), firm_id, n_firms)
    parts.append(exact("run buyers - too_eager_round2 + too_cautious_round2 equals equilibrium_buyers_round2 in every firm",
                       np.array_equal(run_buyers - firms["too_eager_round2"].to_numpy()
                                      + firms["too_cautious_round2"].to_numpy(),
                                      firms["equilibrium_buyers_round2"].to_numpy())))
    parts.append(exact("nobody is both too cautious and too eager",
                       not np.any((comparison["too_cautious"] == 1) & (comparison["too_eager"] == 1))))
    parts.append(exact("no value_lost is below 0", np.all(comparison["value_lost"] >= 0)))
    rows.append(combine("benchmark and analysis", "firm columns and results", parts))
    # 32. gaps
    rows.append(combine("benchmark and analysis", "gaps", [
        compare("mean_abs_crowding_gap_round2", results["mean_abs_crowding_gap_round2"],
                np.abs(firms["crowding"].to_numpy() - equilibrium_crowding).mean()),
        compare("mean_abs_plan_gap_round2", results["mean_abs_plan_gap_round2"],
                np.abs(results["planned_crowding"] - equilibrium_crowding).mean())]))
    # 33. plan curve
    # plan_curve: round 2 run again for every planned crowding of the grid
    plan_curve = make_plan_curve(crowding_grid, worker_value, floor_value, firm_id, cash, point_value, cash_value,
                                 exchange_round2, joins, usable_points, floor_points, worker_block, equilibrium_crowding,
                                 n_firms)
    # saved_plan: the saved plan curve
    saved_plan = run["plan_curve"]
    # same_shape: True when the saved plan curve has the shape and columns of the one made again
    same_shape = plan_curve.shape == saved_plan.shape and list(plan_curve.columns) == list(saved_plan.columns)
    parts = [exact("plan_curve has the same shape and columns", same_shape)]
    if same_shape:
        for column in plan_curve.columns:
            parts.append(compare(f"plan_curve {column}", saved_plan[column].to_numpy(), plan_curve[column].to_numpy()))
    # best_row: the first row of the saved plan curve with the least value lost
    best_row = int(np.argmin(saved_plan["value_lost"].to_numpy()))
    parts.append(compare("best_planned_crowding", results["best_planned_crowding"],
                         saved_plan["planned_crowding"].to_numpy()[best_row]))
    parts.append(compare("value_lost_at_best_plan", results["value_lost_at_best_plan"],
                         saved_plan["value_lost"].to_numpy()[best_row]))
    rows.append(combine("benchmark and analysis", "plan curve", parts))
    return rows


def check_settlement(run, derived):
    """Rows of the settlement checks: the groups, the share sold, each person, the totals, every point counted once and the holdings per point issued."""
    # people: the run's people table
    people = run["people"]
    # firms: the run's firms table
    firms = run["firms"]
    # settings: the run's settings by name
    settings = run["settings"]
    # results: the run's single results by name
    results = run["results"]
    # firm_id: the firm of each person, 0 for no firm
    firm_id = people["firm_id"].to_numpy()
    # joins: each person's join dummy (I_i)
    joins = people["joins_round2"].to_numpy()
    # points_bought: each person's points bought in round 2 (e_i)
    points_bought = people["points_bought_round2"].to_numpy()
    # points: each person's points at issue (B_i)
    points = people["points"].to_numpy()
    # fund_points: each person's points in the fund after the settlement (u_i)
    fund_points = people["fund_points"].to_numpy()
    # cash_after_round2: each person's cash when round 2 closed
    cash_after_round2 = people["cash_after_round2"].to_numpy()
    # cash_after_settlement: each person's cash after the settlement (m_i)
    cash_after_settlement = people["cash_after_settlement"].to_numpy()
    # point_value: the value of a point (q*)
    point_value = results["point_value"]
    # sold_share: the share of their held points every seller gave up (f)
    sold_share = results["sold_share"]
    # total_bought: all points bought on the exchange in round 2 (X^W)
    total_bought = results["total_points_bought_round2"]
    # cash_block: the share of every firm sold in round 1 (a)
    cash_block = settings["cash_block"]
    # locked_share: the share of every point locked in the fund (phi)
    locked_share = settings["locked_share"]
    # held_points: every point each person held when round 2 closed (u0_i)
    held_points = derived["held_points"]
    # sellers: True for everyone who bought no points
    sellers = derived["sellers"]
    # groups: the measure groups of make_groups
    groups = derived["groups"]
    # own_groups: the same groups by this script's own definitions, in the same order
    own_groups = {"everyone": np.ones(len(firm_id), dtype=bool),
                  "passive": (firm_id == 0) | ((firm_id > 0) & (joins == 0)), "outsiders": firm_id == 0,
                  "workers_not_joining": (firm_id > 0) & (joins == 0), "joiners": joins == 1,
                  "joiners_not_buying": (joins == 1) & (points_bought == 0), "buyers": points_bought > 0}
    # same_groups: True while make_groups gives exactly these groups, in this order
    same_groups = list(groups) == list(own_groups)
    for name in own_groups:
        same_groups = same_groups and name in groups and np.array_equal(groups[name], own_groups[name])
    # four_groups: how many of the four groups each person is in
    four_groups = (own_groups["outsiders"].astype(int) + own_groups["workers_not_joining"].astype(int)
                   + own_groups["joiners_not_buying"].astype(int) + own_groups["buyers"].astype(int))
    # expected_sold_share: the points bought over the sellers' held points, 0 when nothing was bought (f)
    if total_bought == 0:
        expected_sold_share = 0.0
    else:
        expected_sold_share = total_bought / held_points[sellers].sum()
    # fund_per_point: each person's fund points per point issued
    fund_per_point = fund_points / points
    # cash_per_point: each person's cash after the settlement per point issued
    cash_per_point = cash_after_settlement / points
    # rows: one row per check of this section
    rows = []
    # 34. groups
    rows.append(combine("settlement", "groups", [
        exact("make_groups gives the groups as defined", same_groups),
        exact("every person is in exactly one of the four groups", np.all(four_groups == 1)),
        exact("every buyer is a joiner", np.all(own_groups["joiners"][own_groups["buyers"]]))]))
    # 35. share sold
    rows.append(combine("settlement", "share sold", [compare("sold_share", sold_share, expected_sold_share)]))
    # 36. each person
    rows.append(combine("settlement", "each person", [
        compare("fund_points", fund_points, np.where(sellers, (1 - sold_share) * held_points, held_points)),
        compare("cash_after_settlement", cash_after_settlement,
                np.where(sellers, cash_after_round2 + sold_share * held_points * point_value, cash_after_round2))]))
    # 37. totals
    rows.append(combine("settlement", "totals", [
        compare("total_fund_points", results["total_fund_points"], fund_points.sum()),
        compare("all cash after the settlement against total_payout", cash_after_settlement.sum(), results["total_payout"]),
        compare("the cash sellers received", (cash_after_settlement - cash_after_round2)[sellers].sum(),
                point_value * total_bought),
        compare("the points sellers gave up", (held_points - fund_points)[sellers].sum(), total_bought)]))
    # 38. every point counted once
    rows.append(combine("settlement", "every point counted once", [
        compare("cash_block * total_points + all points bid + all fund points",
                cash_block * results["total_points"] + firms["demand_round2"].to_numpy().sum() + fund_points.sum(),
                results["total_points"])]))
    # 39. per point issued
    rows.append(combine("settlement", "per point issued", [
        compare("outsiders' fund points per point", fund_per_point[own_groups["outsiders"]],
                (1 - sold_share) * (1 - cash_block)),
        compare("outsiders' cash per point", cash_per_point[own_groups["outsiders"]],
                results["payout_per_point"] + sold_share * (1 - cash_block) * point_value),
        compare("workers_not_joining's fund points per point", fund_per_point[own_groups["workers_not_joining"]],
                (1 - sold_share) * (1 - cash_block)),
        compare("workers_not_joining's cash per point", cash_per_point[own_groups["workers_not_joining"]],
                results["payout_per_point"] + sold_share * (1 - cash_block) * point_value),
        compare("joiners_not_buying's fund points per point", fund_per_point[own_groups["joiners_not_buying"]],
                (1 - sold_share) * locked_share),
        compare("joiners_not_buying's cash per point", cash_per_point[own_groups["joiners_not_buying"]],
                results["payout_per_point"] + sold_share * locked_share * point_value),
        compare("buyers' fund points per point", fund_per_point[own_groups["buyers"]], locked_share),
        compare("buyers' cash per point", cash_per_point[own_groups["buyers"]], 0.0)]))
    return rows


def check_holdings(run, derived):
    """Rows of the holdings checks: every firm owned once, the value of a fund point, wealth, its totals, the average value per point and equal footing for the passive people."""
    # people: the run's people table
    people = run["people"]
    # firms: the run's firms table
    firms = run["firms"]
    # settings: the run's settings by name
    settings = run["settings"]
    # results: the run's single results by name
    results = run["results"]
    # cash_block: the share of every firm sold in round 1 (a)
    cash_block = settings["cash_block"]
    # payout_share: the share of round 1 cash paid out (lambda_C)
    payout_share = settings["payout_share"]
    # cash_value: the value of one unit of cash (lambda bar)
    cash_value = settings["cash_value"]
    # point_value: the value of a point (q*)
    point_value = results["point_value"]
    # points: each person's points at issue (B_i)
    points = people["points"].to_numpy()
    # first_price: each firm's first price (p0_j)
    first_price = firms["first_price"].to_numpy()
    # wealth_at_face: each person's wealth with cash at face, by this script's own formula (w_i)
    wealth_at_face = derived["wealth_at_face"]
    # wealth_at_cash_value: each person's wealth with cash at cash_value, by this script's own formula (w^lambda_i)
    wealth_at_cash_value = derived["wealth_at_cash_value"]
    # wealth: each person's holdings by sim/outcomes.py
    wealth = make_wealth(people["cash_after_settlement"].to_numpy(), people["shares_round2"].to_numpy(), first_price,
                         people["firm_id"].to_numpy(), people["fund_points"].to_numpy(), derived["fund_point_value"],
                         cash_value)
    # passive: True for the outsiders and the workers who did not join
    passive = derived["groups"]["passive"]
    # rows: one row per check of this section
    rows = []
    # 40. every firm owned once
    rows.append(combine("holdings", "every firm owned once", [
        compare("cash_block + worker_shares_held + fund_share_after_round2",
                cash_block + derived["worker_shares_held"] + firms["fund_share_after_round2"].to_numpy(), 1.0)]))
    # 41. value of a fund point
    rows.append(combine("holdings", "value of a fund point", [
        compare("make_fund_point_value", derived["fund_point_value"], derived["own_fund_point_value"])]))
    # 42. wealth, and the saved wealth columns when the run has them
    parts = [compare("make_wealth's wealth_at_face", wealth["wealth_at_face"], wealth_at_face),
             compare("make_wealth's wealth_at_cash_value", wealth["wealth_at_cash_value"], wealth_at_cash_value)]
    if "wealth_at_face" in people.columns:
        parts.append(compare("the saved wealth_at_face", people["wealth_at_face"].to_numpy(), wealth_at_face))
    if "wealth_at_cash_value" in people.columns:
        parts.append(compare("the saved wealth_at_cash_value", people["wealth_at_cash_value"].to_numpy(),
                             wealth_at_cash_value))
    rows.append(combine("holdings", "wealth", parts))
    # 43. wealth adds up
    rows.append(combine("holdings", "wealth adds up", [
        compare("wealth at face", wealth_at_face.sum(), results["total_payout"] + (1 - cash_block) * first_price.sum()),
        compare("wealth at cash value", wealth_at_cash_value.sum(),
                cash_value * results["total_payout"] + (1 - cash_block) * first_price.sum())]))
    # 44. average value per point
    rows.append(combine("holdings", "average value per point", [
        compare("at face", wealth_at_face.sum() / (point_value * points.sum()),
                (1 - cash_block) + payout_share * cash_block),
        compare("at cash value", wealth_at_cash_value.sum() / (point_value * points.sum()),
                (1 - cash_block) + cash_value * payout_share * cash_block)]))
    # 45. same situation, same result
    if passive.sum() == 0:
        rows.append(skipped("holdings", "same situation, same result", "nobody is passive"))
        return rows
    # passive_at_face: each passive person's wealth at face per point at full value
    passive_at_face = wealth_at_face[passive] / (point_value * points[passive])
    # passive_at_cash_value: each passive person's wealth at cash value per point at full value
    passive_at_cash_value = wealth_at_cash_value[passive] / (point_value * points[passive])
    rows.append(combine("holdings", "same situation, same result", [
        compare("passive value per point at face against the first passive person's", passive_at_face, passive_at_face[0]),
        compare("passive value per point at cash value against the first passive person's", passive_at_cash_value,
                passive_at_cash_value[0])]))
    return rows


def check_measures(run, derived):
    """Rows of the measures checks: passive wealth against points, the transfer, the Gini, the top group and the saved outcome results."""
    # people: the run's people table
    people = run["people"]
    # firms: the run's firms table
    firms = run["firms"]
    # bids: the run's round 1 bids table
    bids = run["bids"]
    # settings: the run's settings by name
    settings = run["settings"]
    # results: the run's single results by name
    results = run["results"]
    # points: each person's points at issue (B_i)
    points = people["points"].to_numpy()
    # wealth_at_face: each person's wealth with cash at face, by this script's own formula (w_i)
    wealth_at_face = derived["wealth_at_face"]
    # wealth_at_cash_value: each person's wealth with cash at cash_value, by this script's own formula (w^lambda_i)
    wealth_at_cash_value = derived["wealth_at_cash_value"]
    # passive: True for the outsiders and the workers who did not join
    passive = derived["groups"]["passive"]
    # joiners: True for the workers who took part in round 2
    joiners = derived["groups"]["joiners"]
    # wealths: both wealths by name
    wealths = {"wealth at face": wealth_at_face, "wealth at cash value": wealth_at_cash_value}
    # measured: points and both wealths by name, for the checks that run on each
    measured = {"points": points, "wealth at face": wealth_at_face, "wealth at cash value": wealth_at_cash_value}
    # rows: one row per check of this section
    rows = []
    # 46. passive wealth follows points
    if passive.sum() == 0:
        rows.append(skipped("measures", "passive wealth follows points", "nobody is passive"))
    else:
        rows.append(combine("measures", "passive wealth follows points", [
            compare("Gini of passive wealth at face against their points", make_gini(wealth_at_face[passive]),
                    make_gini(points[passive])),
            compare("Gini of passive wealth at cash value against their points", make_gini(wealth_at_cash_value[passive]),
                    make_gini(points[passive]))]))
    # 47. transfer
    # parts: each part of this check
    parts = []
    for label, wealth in wealths.items():
        # average: all wealth per point issued
        average = wealth.sum() / points.sum()
        # joiners_side: what the joiners hold above the average per point
        joiners_side = wealth[joiners].sum() - average * points[joiners].sum()
        # passive_side: what the passive people hold below the average per point
        passive_side = average * points[passive].sum() - wealth[passive].sum()
        parts.append(compare(f"the joiners' gain against the passive people's loss, {label}", joiners_side, passive_side))
        parts.append(compare(f"make_transfer, {label}", make_transfer(wealth, points, joiners), joiners_side))
    rows.append(combine("measures", "transfer", parts))
    # 48. gini
    parts = []
    # pairwise: the arrays small enough for the double sum over all pairs
    pairwise = {"first_price": firms["first_price"].to_numpy(), "bid values": bids["value"].to_numpy()}
    for label, values in pairwise.items():
        # gaps: every pairwise gap |v_i - v_k|
        gaps = np.abs(values[:, None] - values[None, :])
        # double_sum: the Gini by its definition, sum_i sum_k |v_i - v_k| / (2 n^2 mean)
        double_sum = gaps.sum() / (2 * len(values) ** 2 * values.mean())
        parts.append(compare(f"make_gini on {label} against the double sum", make_gini(values), double_sum))
    for label, values in measured.items():
        # lorenz: the Lorenz curve of the values
        lorenz = make_lorenz_curve(values)
        # people_share: the share of people counted from the poorest, x
        people_share = lorenz["people_share"]
        # value_share: the share of the total they hold, y
        value_share = lorenz["value_share"]
        # lorenz_gini: one less twice the area under the curve, by trapezoids
        lorenz_gini = 1 - ((people_share[1:] - people_share[:-1]) * (value_share[1:] + value_share[:-1])).sum()
        parts.append(compare(f"make_gini on {label} against the Lorenz curve", make_gini(values), lorenz_gini))
    rows.append(combine("measures", "gini", parts))
    # 49. top group
    if "top_group" not in settings:
        rows.append(skipped("measures", "top group", "the run has no top_group setting"))
    else:
        # top_group: the share of people in the top group
        top_group = settings["top_group"]
        # n_top: the people the top group holds
        n_top = int(round(top_group * settings["n_people"]))
        parts = []
        for label, values in measured.items():
            # in_top: True for the people in the top group by these values
            in_top = make_top_group(values, top_group)
            # nobody_richer_outside: True when nobody outside the top group holds more than anyone in it
            nobody_richer_outside = bool(in_top.all() or values[in_top].min() >= values[~in_top].max())
            parts.append(exact(f"the top group by {label} holds int(round(top_group * n_people)) people",
                               in_top.sum() == n_top))
            parts.append(exact(f"nobody outside the top group by {label} holds more than anyone in it",
                               nobody_richer_outside))
            parts.append(compare(f"make_top_share on {label}", make_top_share(values, top_group),
                                 values[in_top].sum() / values.sum()))
        rows.append(combine("measures", "top group", parts))
    # 50. saved outcome results
    # saved_names: the outcome results the run saved
    saved_names = [name for name in OUTCOME_NAMES if name in results]
    if len(saved_names) == 0:
        rows.append(skipped("measures", "saved outcome results",
                            "none saved; the run was saved before the final holdings cells"))
        return rows
    if "top_group" not in settings:
        rows.append(report("measures", "saved outcome results", False,
                           "outcome results saved without a top_group setting to recompute them"))
        return rows
    # The steps of the final holdings cells on the saved tables: the owners first, as the notebook stops there
    check_owners(settings["cash_block"], derived["worker_shares_held"], firms["fund_share_after_round2"].to_numpy())
    # fund_point_value: the value of a fund point (h)
    fund_point_value = make_fund_point_value(firms["fund_share_after_round2"].to_numpy(), firms["first_price"].to_numpy(),
                                             results["total_fund_points"])
    # wealth: each person's holdings at first prices
    wealth = make_wealth(people["cash_after_settlement"].to_numpy(), people["shares_round2"].to_numpy(),
                         firms["first_price"].to_numpy(), people["firm_id"].to_numpy(), people["fund_points"].to_numpy(),
                         fund_point_value, settings["cash_value"])
    # measure_groups: the measure groups
    measure_groups = make_groups(people["firm_id"].to_numpy(), people["joins_round2"].to_numpy(),
                                 people["points_bought_round2"].to_numpy())
    # group_table: each group's holdings and value per point
    group_table = make_group_table(measure_groups, points, people["cash_after_settlement"].to_numpy(),
                                   wealth["shares_value"], wealth["fund_value"], wealth["wealth_at_face"],
                                   wealth["wealth_at_cash_value"], results["point_value"])
    # firm_results: the firm measures made again
    firm_results = make_firm_results(firms["first_price"].to_numpy(), firms["book_value"].to_numpy(),
                                     firms["reserve"].to_numpy(), firms["cash_paid"].to_numpy(),
                                     firms["top_value"].to_numpy(), firms["unsold_round2"].to_numpy(),
                                     firms["demand_round2"].to_numpy(), firms["worker_price"].to_numpy(),
                                     results["point_value"], settings["worker_block"])
    # wealth_results: the wealth measures made again
    wealth_results = make_wealth_results(measure_groups, group_table, wealth["wealth_at_face"], wealth["wealth_at_cash_value"],
                                         points, people["cash_after_settlement"].to_numpy(), fund_point_value,
                                         results["point_value"], settings["cash_value"], settings["top_group"])
    # recomputed: all 44 outcome results made again, in their order
    recomputed = {**firm_results, **wealth_results}
    # missing: outcome results the run did not save
    missing = [name for name in recomputed if name not in results]
    # different: outcome results saved with another value
    different = [name for name in recomputed if name in results and not agree(results[name], recomputed[name])]
    # problems: what differed, each in a few words
    problems = []
    if list(recomputed) != OUTCOME_NAMES:
        problems.append("the outcome functions give other names than OUTCOME_NAMES")
    if len(missing) > 0:
        problems.append(f"missing: {', '.join(missing)}")
    if len(different) > 0:
        problems.append(f"different: {', '.join(different)}")
    rows.append(report("measures", "saved outcome results", len(problems) == 0, "; ".join(problems)))
    return rows


def check_sizes(run, derived):
    """Rows of the sizes checks: the deal and the limits, which blocks fill, and workers against outsiders."""
    # people: the run's people table
    people = run["people"]
    # firms: the run's firms table
    firms = run["firms"]
    # settings: the run's settings by name
    settings = run["settings"]
    # results: the run's single results by name
    results = run["results"]
    # names: the three checks of this section, in order
    names = ["the deal and the limits", "which blocks fill", "workers against outsiders"]
    # saved: the size results and size columns the run saved
    saved = [name for name in SIZE_NAMES if name in results] + [name for name in SIZE_COLUMNS if name in firms.columns]
    if len(saved) == 0:
        return [skipped("sizes", name, "none saved; the run was saved before the sizes cells") for name in names]
    if len(saved) < len(SIZE_NAMES) + len(SIZE_COLUMNS):
        # missing: the size results and columns the run did not save
        missing = [name for name in SIZE_NAMES + SIZE_COLUMNS if name not in saved]
        return [report("sizes", name, False, f"only part of the sizes is saved; missing: {', '.join(missing)}")
                for name in names]
    # cash_block: the share of every firm sold in round 1 (a)
    cash_block = settings["cash_block"]
    # worker_block: the share sold to the firm's own workers in round 2 (w)
    worker_block = settings["worker_block"]
    # locked_share: the share of every point locked in the fund (phi)
    locked_share = settings["locked_share"]
    # payout_share: the share of round 1 cash paid out (lambda_C)
    payout_share = settings["payout_share"]
    # join_chance: the chance that a worker joins round 2 (eta_W)
    join_chance = settings["join_chance"]
    # point_value: the value of a point (q*)
    point_value = results["point_value"]
    # n_firms: firms in the pool
    n_firms = settings["n_firms"]
    # firm_id: the firm of each person, 0 for no firm
    firm_id = people["firm_id"].to_numpy()
    # points: each person's points at issue (B_i)
    points = people["points"].to_numpy()
    # usable_points: each person's usable points
    usable_points = people["usable_points"].to_numpy()
    # workers: True for each person who works in a firm of the pool
    workers = firm_id > 0
    # floor_points: the usable points of each firm's workers (V^U_j)
    floor_points = derived["floor_points"]
    # top_up_ratio: points a buyer adds per usable point (mu)
    top_up_ratio = make_top_up_ratio(payout_share, cash_block, locked_share)
    # workers_points_share: the workers' share of all points, from the people file (psi)
    workers_points_share = points[workers].sum() / points.sum()
    # no_gift_block: the share of every firm the workers' usable points are worth at point_value ((1 - a - phi) psi)
    no_gift_block = (1 - cash_block - locked_share) * workers_points_share
    # worker_deal: the worker block over the no-gift block (delta)
    worker_deal = divide_or_nan(worker_block, no_gift_block)
    # average_floor_value: floor_value_per_point over point_value, averaged over the firms by their floors
    average_floor_value = divide_or_nan((floor_points * firms["floor_value_per_point"].to_numpy()).sum(),
                                        point_value * floor_points.sum())
    # buying_needed: the buyers' share of the joiners' points a block needs at the expected turnout
    if join_chance >= 1:
        buying_needed = 0.0
    else:
        buying_needed = divide_or_nan(1 - join_chance, join_chance * top_up_ratio)
    # max_sold_share: the most any seller can be asked to give up, every worker buying and only outsiders selling
    max_sold_share = divide_or_nan(payout_share * cash_block * workers_points_share,
                                   (1 - cash_block) * (1 - workers_points_share))
    # rows: one row per check of this section
    rows = []
    # 51. the deal and the limits
    parts = [compare("workers_points_share", results["workers_points_share"], workers_points_share),
             compare("make_workers_points_share", make_workers_points_share(points, firm_id), workers_points_share),
             compare("the firms' worker_points over total_points", firms["worker_points"].sum() / results["total_points"],
                     workers_points_share),
             compare("no_gift_block", results["no_gift_block"], no_gift_block),
             compare("make_no_gift_block", make_no_gift_block(cash_block, locked_share, workers_points_share), no_gift_block),
             compare("worker_deal", results["worker_deal"], worker_deal),
             compare("make_worker_deal", make_worker_deal(worker_block, no_gift_block), worker_deal),
             compare("the deal against floor_value_per_point averaged by floor", worker_deal, average_floor_value),
             compare("turnout_floor", results["turnout_floor"], 1 / (1 + top_up_ratio)),
             compare("make_turnout_floor", make_turnout_floor(top_up_ratio), 1 / (1 + top_up_ratio)),
             compare("buying_needed", results["buying_needed"], buying_needed),
             compare("make_buying_needed", make_buying_needed(join_chance, top_up_ratio), buying_needed),
             compare("max_sold_share", results["max_sold_share"], max_sold_share),
             compare("make_max_sold_share", make_max_sold_share(payout_share, cash_block, workers_points_share),
                     max_sold_share)]
    # The limit on the share sold does not exist without outsiders
    if not np.isnan(max_sold_share):
        parts.append(exact("sold_share is at most max_sold_share", results["sold_share"] <= max_sold_share))
    rows.append(combine("sizes", "the deal and the limits", parts))
    # 52. which blocks fill
    # joiners_points: the usable points of each firm's joiners
    joiners_points = firm_totals(np.where(people["joins_round2"].to_numpy() == 1, usable_points, 0.0), firm_id, n_firms)
    # buyers_points: the usable points of each firm's buyers
    buyers_points = firm_totals(np.where(people["points_bought_round2"].to_numpy() > 0, usable_points, 0.0), firm_id,
                                n_firms)
    # joiners_points_share: the joiners' share of each firm's usable points, 0 for a firm with none (eta_j)
    joiners_points_share = np.divide(joiners_points, floor_points, out=np.zeros(n_firms), where=floor_points > 0)
    # buyers_points_share: the buyers' share of the joiners' usable points, 0 where nobody joins (epsilon_j)
    buyers_points_share = np.divide(buyers_points, joiners_points, out=np.zeros(n_firms), where=joiners_points > 0)
    # fill_shares: the same two shares by sim/sizes.py
    fill_shares = make_fill_shares(people["joins_round2"].to_numpy(), people["points_bought_round2"].to_numpy(),
                                   usable_points, firm_id, n_firms)
    # demand_over_floor: each firm's bids over its floor from the two shares (eta_j (1 + mu epsilon_j))
    demand_over_floor = joiners_points_share * (1 + top_up_ratio * buyers_points_share)
    # bids_over_floor: the same straight from the saved bids, 0 for a firm with no floor (D_j / V^U_j)
    bids_over_floor = np.divide(firms["demand_round2"].to_numpy(), floor_points, out=np.zeros(n_firms),
                                where=floor_points > 0)
    rows.append(combine("sizes", "which blocks fill", [
        compare("joiners_points_share_round2", firms["joiners_points_share_round2"].to_numpy(), joiners_points_share),
        compare("buyers_points_share_round2", firms["buyers_points_share_round2"].to_numpy(), buyers_points_share),
        compare("make_fill_shares' joiners_points_share", fill_shares["joiners_points_share"], joiners_points_share),
        compare("make_fill_shares' buyers_points_share", fill_shares["buyers_points_share"], buyers_points_share),
        compare("make_demand_over_floor", make_demand_over_floor(joiners_points_share, buyers_points_share, top_up_ratio),
                demand_over_floor),
        compare("demand_round2 over the floor against the two shares", bids_over_floor, demand_over_floor),
        compare("unsold_round2 against the two shares", firms["unsold_round2"].to_numpy(),
                worker_block * (1 - np.minimum(1, demand_over_floor)))]))
    # 53. workers against outsiders
    if workers.sum() == 0 or workers.sum() == len(workers):
        rows.append(skipped("sizes", "workers against outsiders", "the run has no workers or no outsiders"))
        return rows
    # parts: the parts of check 53, cash at face and then at cash value
    parts = []
    for label, wealth in [("at_face", derived["wealth_at_face"]), ("at_cash_value", derived["wealth_at_cash_value"])]:
        # workers_value: the workers' wealth over the full value of their points (r bar_ins)
        workers_value = wealth[workers].sum() / (point_value * points[workers].sum())
        # outsiders_value: the outsiders' wealth over the full value of their points (r bar_out)
        outsiders_value = wealth[~workers].sum() / (point_value * points[~workers].sum())
        # everyone_value: everyone's wealth over the full value of all points (r bar)
        everyone_value = wealth.sum() / (point_value * points.sum())
        # premium: the workers' premium, a worker's value per point over an outsider's (R)
        premium = divide_or_nan(workers_value, outsiders_value)
        parts.append(compare(f"workers_value_per_point_{label}", results[f"workers_value_per_point_{label}"], workers_value))
        parts.append(compare(f"workers_over_outsiders_{label}", results[f"workers_over_outsiders_{label}"], premium))
        parts.append(compare(f"everyone's value per point {label} against psi r_workers + (1 - psi) r_outsiders",
                             everyone_value,
                             workers_points_share * workers_value + (1 - workers_points_share) * outsiders_value))
        parts.append(compare(f"the outsiders' value per point {label} against the frontier", outsiders_value,
                             make_frontier(everyone_value, workers_points_share, premium)))
    rows.append(combine("sizes", "workers against outsiders", parts))
    return rows


def main(arguments):
    """Exit code of a check of the run folder named in arguments: 0 when every check passes, 1 when any fails, 2 without a folder."""
    if len(arguments) == 0:
        print("usage: venv/bin/python check_run.py runs/run_01")
        return 2
    # folder: the run folder to check
    folder = Path(arguments[0])
    if not folder.is_dir():
        raise ValueError(f"{folder} is not a folder")
    # numbers_files: the files in the folder whose names end in numbers.csv; a run has exactly one
    numbers_files = sorted(path.name for path in folder.iterdir() if path.name.endswith("numbers.csv"))
    if len(numbers_files) != 1:
        raise ValueError(f"{folder} must hold exactly one file whose name ends in numbers.csv, not {len(numbers_files)}")
    # prefix: the start of every file name of the run, such as 1_
    prefix = numbers_files[0][:-len("numbers.csv")]
    # run: the run's seven files
    run = load_run(folder, prefix)
    print(f"Checking {folder}: {len(run['settings'])} settings and {len(run['results'])} results")
    # derived: what several checks share, worked out once
    derived = make_derived(run)
    # rows: every check's row, section by section
    rows = (check_world(run, derived) + check_round1(run, derived) + check_payout_and_exchange(run, derived)
            + check_round2(run, derived) + check_benchmark_and_analysis(run, derived) + check_settlement(run, derived)
            + check_holdings(run, derived) + check_measures(run, derived) + check_sizes(run, derived))
    for status, section, name, detail in rows:
        if status == "PASS":
            print(f"PASS  {section}: {name}")
        else:
            print(f"{status}  {section}: {name} ({detail})")
    # statuses: the status of every check, in order
    statuses = [row[0] for row in rows]
    print(f"{len(rows)} checks: {statuses.count('PASS')} pass, {statuses.count('FAIL')} fail, "
          f"{statuses.count('SKIP')} skipped")
    if statuses.count("FAIL") > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
