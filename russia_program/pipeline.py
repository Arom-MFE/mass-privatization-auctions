"""One world run end to end: our design and the Russian program as designed and as it turned out, with their measures and tables; it stands in for a notebook."""

import numpy as np
import pandas as pd

from sim.worker_auction import firm_totals
from sim.outcomes import make_group_table, divide_or_nan
from russia_program.replay import replay_world, replay_design
from russia_program.vouchers import draw_voucher_program, run_voucher_program
from russia_program.measures import make_design_groups, make_program_groups, make_comparison, make_system_measures

# SYSTEMS: the three runs on every world, in the order of every table
SYSTEMS = ["design", "russia_as_designed", "russia_as_it_turned_out"]


def pick_weights(name, world):
    """The firms' weights named by a home_by or pooled_by setting: headcount, book_value or first_price."""
    if name not in ["headcount", "book_value", "first_price"]:
        raise ValueError(f"points can land by headcount, book_value or first_price, not {name!r}")
    return world[name]


def run_program(world, draws, rules, cash_value):
    """The voucher program run once on the world with the given rules, everything by name."""
    return run_voucher_program(world["points"], world["firm_id"], world["book_value"], world["first_price"],
                               draws["use_coin"], draws["firm_coin"], rules["insider_block"], rules["auction_block"],
                               rules["state_block"], rules["price_over_book"], rules["sold_share"], rules["fund_share"],
                               rules["insider_buy_share"], pick_weights(rules["home_by"], world),
                               pick_weights(rules["pooled_by"], world), cash_value)


def measure_design(world, design, settings):
    """Our design's measures and group table: the 24 comparison measures followed by the 13 system measures."""
    # points: each person's points at issue (B_i)
    points = world["points"]
    # firm_id: the firm of each person, 0 for no firm
    firm_id = world["firm_id"]
    # first_price: each firm's first price (p0_j)
    first_price = world["first_price"]
    # n_firms: firms in the pool
    n_firms = settings["n_firms"]
    # groups: the shared groups and our design's own
    groups = make_design_groups(firm_id, design["joins"], design["points_bought"])
    # group_table: each group's holdings and value per point
    group_table = make_group_table(groups, points, design["cash"], design["shares_value"], design["fund_value"],
                                   design["wealth_at_face"], design["wealth_at_cash_value"], world["point_value"])
    # comparison: the 24 measures both systems share
    comparison = make_comparison(group_table, design["wealth_at_face"], design["wealth_at_cash_value"], points, firm_id,
                                 world["point_value"], settings["top_group"])
    # stakes: each firm's owners: the cash block's investor, the workers' shares and the fund
    stakes = {"investors": np.full(n_firms, settings["cash_block"]), "workers": firm_totals(design["shares"], firm_id, n_firms),
              "citizens": np.zeros(n_firms), "funds": design["fund_share"], "state": np.zeros(n_firms)}
    # system: the 13 system measures; the exchange pays point_value for a point, a held point is a fund point, workers pay the points they bid
    system = make_system_measures(stakes, first_price, design["total_cash_paid"], design["tax"], design["total_payout"],
                                  world["point_value"], design["fund_point_value"], world["point_value"],
                                  settings["cash_value"], world["point_value"] * design["demand"].sum(),
                                  design["shares_value"].sum(), (world["cash_paid"] > 0).sum() / n_firms)
    return {"measures": {**comparison, **system}, "group_table": group_table}


def measure_program(world, result, settings):
    """A Russian run's measures and group table: the 24 comparison measures followed by the 13 system measures."""
    # points: each person's points at issue (B_i)
    points = world["points"]
    # firm_id: the firm of each person, 0 for no firm
    firm_id = world["firm_id"]
    # groups: the shared groups and the Russian program's own
    groups = make_program_groups(firm_id, result["sells"], result["in_fund"], result["bids"])
    # group_table: each group's holdings and value per point
    group_table = make_group_table(groups, points, result["cash"], result["shares_value"], result["fund_value"],
                                   result["wealth_at_face"], result["wealth_at_cash_value"], world["point_value"])
    # comparison: the 24 measures both systems share
    comparison = make_comparison(group_table, result["wealth_at_face"], result["wealth_at_cash_value"], points, firm_id,
                                 world["point_value"], settings["top_group"])
    # system: the 13 system measures; the sellers' cash is all the cash raised, the state gets none, and no firm has a cash price before points are spent
    system = make_system_measures(result["stakes"], world["first_price"], result["cash"].sum(), 0.0, result["cash"].sum(),
                                  result["voucher_price"], result["pooled_point_value"], world["point_value"],
                                  settings["cash_value"], result["voucher_price"] * result["workers_points_paid"],
                                  result["workers_shares_value"], 0.0)
    return {"measures": {**comparison, **system}, "group_table": group_table}


def make_cash_part_to_match(world, result, measures, design_measures):
    """Share of the cash part workers would have to pay for workers over outsiders at face to fall to our design's (kappa*)."""
    # points: each person's points at issue (B_i)
    points = world["points"]
    # workers_full_value: the workers' points at point_value, their full value at first prices
    workers_full_value = world["point_value"] * points[world["firm_id"] > 0].sum()
    # gap: the workers' value per point above our design's premium times the outsiders' value per point
    gap = (measures["workers_value_per_point_at_face"]
           - design_measures["workers_over_outsiders_at_face"] * measures["outsiders_value_per_point_at_face"])
    return divide_or_nan(gap * workers_full_value, result["cash_part"].sum())


def make_program_results(world, result, measures, design_measures):
    """The 24 numbers of a Russian run by name: the prices of a point, the subscription, the uses of points and the auctions."""
    # firm_id: the firm of each person, 0 for no firm
    firm_id = world["firm_id"]
    return {
        # what a point is worth and what it sells for
        "point_value": world["point_value"],
        "face_value": result["face_value"],
        "pooled_point_value": result["pooled_point_value"],
        "voucher_price": result["voucher_price"],
        "discount_to_face": 1 - result["voucher_price"] / result["face_value"],
        # the closed subscription and its cash part
        "voucher_part_of_subscription": divide_or_nan(result["face_value"] * result["points_tendered"].sum(),
                                                      result["official_price"].sum()),
        "official_price_over_block_value": divide_or_nan(result["official_price"].sum(), result["block_value"]),
        "cash_part_over_block_value": divide_or_nan(result["cash_part"].sum(), result["block_value"]),
        "cash_part_to_match_design": make_cash_part_to_match(world, result, measures, design_measures),
        "lowest_tender_share": result["tender_share"].min(),
        "outsider_share": result["outsider_share"],
        # the people by what they did with their points
        "workers": int((firm_id > 0).sum()),
        "sellers": int(result["sells"].sum()),
        "fund_holders": int(result["in_fund"].sum()),
        "direct_bidders": int(result["bids"].sum()),
        # where the points went
        "points_tendered": result["points_tendered"].sum(),
        "points_bid_directly": result["points_bid"].sum(),
        "fund_points": result["fund_points_total"],
        "sold_points": result["sold_points_total"],
        "insider_bought_points": result["insider_bought"].sum(),
        "cash_paid_for_points": result["cash"].sum(),
        # what a point buys across the auctions, over point_value, and the firms nobody bid in
        "lowest_auction_value_per_point": result["value_per_point"].min() / world["point_value"],
        "highest_auction_value_per_point": result["value_per_point"].max() / world["point_value"],
        "unsold_firms": int((result["unsold"] > 0).sum()),
    }


def run_world(settings, rules):
    """One world run end to end by name: the world, the program's draws, our design, the two Russian runs and every run's measures."""
    # world: the people, firms and first prices
    world = replay_world(settings)
    # design: our design on the world
    design = replay_design(world, settings)
    # draws: the voucher program's coins
    draws = draw_voucher_program(settings["seed"], settings["n_people"])
    # russia_as_designed: the Russian program with the rules as given
    russia_as_designed = run_program(world, draws, rules, settings["cash_value"])
    # russia_as_it_turned_out: the same with company money buying turned_out_insider_buy_share of the sold points
    russia_as_it_turned_out = run_program(world, draws, {**rules, "insider_buy_share": rules["turned_out_insider_buy_share"]},
                                          settings["cash_value"])
    # measured: each system's measures and group table, in the order of SYSTEMS
    measured = {"design": measure_design(world, design, settings),
                "russia_as_designed": measure_program(world, russia_as_designed, settings),
                "russia_as_it_turned_out": measure_program(world, russia_as_it_turned_out, settings)}
    return {"world": world, "draws": draws, "design": design, "russia_as_designed": russia_as_designed,
            "russia_as_it_turned_out": russia_as_it_turned_out, "measured": measured}


def make_variants(rules, outsider_share):
    """Eleven (name, rules) pairs, each the rules with one thing changed; every variant fits any world the run itself fits."""
    # spare_share: the share of all points outsiders bid directly
    spare_share = max(0.0, outsider_share - rules["sold_share"] - rules["fund_share"])
    return [("as_designed", rules),
            ("as_it_turned_out", {**rules, "insider_buy_share": rules["turned_out_insider_buy_share"]}),
            ("no_voucher_market", {**rules, "sold_share": 0.0}),
            ("everyone_in_the_fund", {**rules, "sold_share": 0.0, "fund_share": outsider_share}),
            ("more_points_sold", {**rules, "sold_share": rules["sold_share"] + spare_share / 2}),
            ("more_points_in_the_fund", {**rules, "fund_share": rules["fund_share"] + spare_share / 2}),
            ("half_bought_with_company_money",
             {**rules, "insider_buy_share": (rules["insider_buy_share"] + rules["turned_out_insider_buy_share"]) / 2}),
            ("pooled_by_book_value", {**rules, "pooled_by": "book_value"}),
            ("pooled_by_first_price", {**rules, "pooled_by": "first_price"}),
            ("home_by_book_value", {**rules, "home_by": "book_value"}),
            ("free_block", {**rules, "price_over_book": 0.0})]


def make_people_table(run):
    """People table of one world: ids, points, firms and our design's wealth, then the Russian run as designed and as it turned out."""
    # world: the people, firms and first prices
    world = run["world"]
    # designed: the Russian run as designed
    designed = run["russia_as_designed"]
    # turned_out: the Russian run as it turned out
    turned_out = run["russia_as_it_turned_out"]
    return pd.DataFrame({"person_id": np.arange(1, len(world["points"]) + 1), "points": world["points"],
                         "firm_id": world["firm_id"], "design_wealth_at_face": run["design"]["wealth_at_face"],
                         "design_wealth_at_cash_value": run["design"]["wealth_at_cash_value"],
                         "voucher_use": designed["voucher_use"], "bid_firm": designed["bid_firm"],
                         "points_tendered": designed["points_tendered"], "points_bid": designed["points_bid"],
                         "shares": designed["shares"], "fund_points": designed["fund_points"], "cash": designed["cash"],
                         "wealth_at_face": designed["wealth_at_face"], "wealth_at_cash_value": designed["wealth_at_cash_value"],
                         "turned_out_shares": turned_out["shares"],
                         "turned_out_wealth_at_face": turned_out["wealth_at_face"],
                         "turned_out_wealth_at_cash_value": turned_out["wealth_at_cash_value"]})


def make_firms_table(run):
    """Firms table of one world: ids, headcounts, book values and first prices, then the Russian run as designed and the owners as it turned out."""
    # world: the people, firms and first prices
    world = run["world"]
    # designed: the Russian run as designed
    designed = run["russia_as_designed"]
    # turned_out_stakes: each firm's owners as it turned out
    turned_out_stakes = run["russia_as_it_turned_out"]["stakes"]
    return pd.DataFrame({"firm_id": np.arange(1, len(world["first_price"]) + 1), "headcount": world["headcount"],
                         "book_value": world["book_value"], "first_price": world["first_price"],
                         "worker_points": designed["worker_points"], "official_price": designed["official_price"],
                         "tender_share": designed["tender_share"], "cash_part": designed["cash_part"],
                         "direct_demand": designed["direct_demand"], "fund_demand": designed["fund_demand"],
                         "bought_demand": designed["bought_demand"], "demand": designed["demand"],
                         "point_price": designed["point_price"], "value_per_point": designed["value_per_point"],
                         "unsold": designed["unsold"], "investors_stake": designed["stakes"]["investors"],
                         "workers_stake": designed["stakes"]["workers"], "citizens_stake": designed["stakes"]["citizens"],
                         "funds_stake": designed["stakes"]["funds"], "state_stake": designed["stakes"]["state"],
                         "turned_out_investors_stake": turned_out_stakes["investors"],
                         "turned_out_workers_stake": turned_out_stakes["workers"]})
