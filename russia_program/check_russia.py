"""Checks a saved Russian run against every rule of the voucher program and against the code that made it, recomputed from its files; changes nothing. From the repo root: venv/bin/python -m russia_program.check_russia runs/run_01_russia"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sim.files import load_run
from sim.worker_auction import firm_totals
from russia_program.files import WORLDS, load_russia_run
from russia_program.vouchers import (check_program_split, check_program_shares, draw_voucher_program, make_use_chances,
                                     make_voucher_uses, make_use_labels, make_home_firms)
from russia_program.pipeline import SYSTEMS, run_world, make_people_table, make_firms_table
from russia_program.run_russia import (make_world_settings, make_comparison_table, make_results_table, make_groups_table,
                                       make_variants_table, make_seed_rows)

# RELATIVE_TOLERANCE: how close two floats must be to agree, relative to each value; rounding sits far below, and the two tolerances are the only numbers typed in
RELATIVE_TOLERANCE = 1e-9
# ABSOLUTE_TOLERANCE: how close two floats must be to agree, in absolute terms
ABSOLUTE_TOLERANCE = 1e-9

# WORLD_LABELS: each world's words in the section names of the program checks
WORLD_LABELS = {"equal_points": "equal points", "our_points": "our points"}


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
    seen_array = np.atleast_1d(np.asarray(seen, dtype=float)).ravel()
    # expected_array: what the rule gives, as floats; a single number is compared with every value
    expected_array = np.atleast_1d(np.asarray(expected, dtype=float)).ravel()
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


def different_columns(saved, fresh):
    """The columns where a saved table differs from the same table built again: floats with agree, words, whole numbers and True/False exactly."""
    if list(saved.columns) != list(fresh.columns):
        return [f"the columns are {list(saved.columns)}, not {list(fresh.columns)}"]
    if len(saved) != len(fresh):
        return [f"{len(saved)} rows, not {len(fresh)}"]
    # different: the name of each column that differs
    different = []
    for name in fresh.columns:
        # A float column agrees within the tolerances; every other column must be equal value for value
        if fresh[name].dtype.kind == "f":
            # holds: True when the column agrees
            holds = agree(saved[name].to_numpy(), fresh[name].to_numpy())
        else:
            holds = np.array_equal(saved[name].to_numpy(), fresh[name].to_numpy())
        if not holds:
            different.append(name)
    return different


def compare_table(label, saved, fresh):
    """One part of a check: a saved table against the same table built again, its detail listing the columns that differ."""
    # different: the columns that differ
    different = different_columns(saved, fresh)
    return (label, len(different) == 0, f"{label}: {', '.join(different)}")


def result_rows(run, world):
    """The saved results rows of one world's two Russian runs, as designed and as it turned out, each with its insider_buy_share."""
    # results: the saved results table
    results = run["results"]
    # in_world: True for the rows of this world
    in_world = results["world"] == world
    # designed: the row of the run as designed
    designed = results[in_world & (results["system"] == "russia_as_designed")].iloc[0]
    # turned_out: the row of the run as it turned out
    turned_out = results[in_world & (results["system"] == "russia_as_it_turned_out")].iloc[0]
    return {"designed": designed, "turned_out": turned_out}


def expected_holdings(people, firms, program, insider_buy_share, voucher_price, pooled_point_value, cash_value):
    """Each person's shares, cash, fund points and wealth both ways, and each firm's shares company money won, by rules 3 to 8 at insider_buy_share."""
    # firm_id: the firm of each person, 0 for no firm
    firm_id = people["firm_id"].to_numpy()
    # points: each person's points (B_i)
    points = people["points"].to_numpy()
    # bid_firm: the firm each person bid in, 0 for nowhere
    bid_firm = people["bid_firm"].to_numpy()
    # points_bid: the points each person bid directly (b_i)
    points_bid = people["points_bid"].to_numpy()
    # voucher_use: what each person did with their points
    voucher_use = people["voucher_use"].to_numpy()
    # worker_points: the points of each firm's workers (V^W_j)
    worker_points = firms["worker_points"].to_numpy()
    # demand: all points bid in each firm (D_j)
    demand = firms["demand"].to_numpy()
    # n_firms: firms in the pool
    n_firms = len(demand)
    # own_worker_points: the points of each person's firm's workers; index 0 is a placeholder 1 for outsiders
    own_worker_points = np.concatenate([[1.0], worker_points])[firm_id]
    # subscription: each worker's share of the insider block by points (w_R B_i / V^W_j)
    subscription = np.where(firm_id > 0, program["insider_block"] * points / own_worker_points, 0.0)
    # own_demand: all points bid in each person's bid firm; index 0 is a placeholder 1 for people who bid nowhere
    own_demand = np.concatenate([[1.0], demand])[bid_firm]
    # auction: the auction block each person wins with their own points
    auction = np.divide(program["auction_block"] * points_bid, own_demand, out=np.zeros(len(points)), where=points_bid > 0)
    # insider_bought: the sold points bid in each firm that its workers bought with company money
    insider_bought = np.where(worker_points > 0, insider_buy_share * firms["bought_demand"].to_numpy(), 0.0)
    # firm_bought: the share of each firm those points win; 0 where nobody bids
    firm_bought = np.divide(program["auction_block"] * insider_bought, demand, out=np.zeros(n_firms), where=demand > 0)
    # bought: each worker's part of it, by points
    bought = np.concatenate([[0.0], firm_bought])[firm_id] * points / own_worker_points
    # shares: everyone's share of the firm they bid in
    shares = subscription + auction + bought
    # fund_points: the points each fund holder placed in the fund
    fund_points = np.where(voucher_use == "fund", points, 0.0)
    # cash: what each seller got for their points at voucher_price (q_R)
    cash = np.where(voucher_use == "sells", points * voucher_price, 0.0)
    # shares_value: everyone's shares at their bid firm's first price; index 0 is a placeholder 0
    shares_value = shares * np.concatenate([[0.0], firms["first_price"].to_numpy()])[bid_firm]
    # fund_value: everyone's fund points at the value of a fund point (h_R)
    fund_value = fund_points * pooled_point_value
    return {"shares": shares, "fund_points": fund_points, "cash": cash, "wealth_at_face": cash + shares_value + fund_value,
            "wealth_at_cash_value": cash_value * cash + shares_value + fund_value, "insider_bought": insider_bought,
            "firm_bought": firm_bought}


def check_inputs(run, design_run, fresh):
    """Rows of the input checks: the design settings, the replay of our design and the program settings."""
    # people: the design run's people table
    people = design_run["people"]
    # program: the saved program settings
    program = run["program"]
    # world: the fresh our_points world
    world = fresh["our_points"]["world"]
    # design: our design on it
    design = fresh["our_points"]["design"]
    # rows: one row per check of this section
    rows = []
    # 1. design settings
    rows.append(combine("inputs", "design settings", [
        exact("the saved design settings are the design run's, in its order",
              list(run["design_settings"].items()) == list(design_run["settings"].items()))]))
    # 2. replay of our design
    rows.append(combine("inputs", "replay of our design", [
        compare("points", world["points"], people["points"].to_numpy()),
        exact("firm_id", np.array_equal(world["firm_id"], people["firm_id"].to_numpy())),
        compare("first_price", world["first_price"], design_run["firms"]["first_price"].to_numpy()),
        compare("wealth_at_face", design["wealth_at_face"], people["wealth_at_face"].to_numpy()),
        compare("wealth_at_cash_value", design["wealth_at_cash_value"], people["wealth_at_cash_value"].to_numpy())]))
    # 3. program settings: each check stops the script with its own message when a setting is wrong
    check_program_split(program["insider_block"], program["auction_block"], program["state_block"])
    check_program_shares(program["price_over_book"], program["sold_share"], program["fund_share"], program["insider_buy_share"])
    check_program_shares(program["price_over_book"], program["sold_share"], program["fund_share"],
                         program["turned_out_insider_buy_share"])
    rows.append(combine("inputs", "program settings", [
        exact("check_program_split and check_program_shares pass, as designed and as it turned out", True)]))
    return rows


def check_worlds(run, design_run, fresh):
    """Rows of the world checks: the same people and firms in both worlds, their points and our design's wealth."""
    # design_people: the design run's people table
    design_people = design_run["people"]
    # design_firms: the design run's firms table
    design_firms = design_run["firms"]
    # settings: the saved design settings
    settings = run["design_settings"]
    # parts_ids: the parts of check 4
    parts_ids = []
    # parts_wealth: the parts of check 6
    parts_wealth = []
    for world in WORLDS:
        # people: the world's saved people table
        people = run["people"][world]
        # firms: the world's saved firms table
        firms = run["firms"][world]
        parts_ids.append(exact(f"{world}: person_id is 1 to n_people",
                               np.array_equal(people["person_id"].to_numpy(), np.arange(1, settings["n_people"] + 1))))
        parts_ids.append(exact(f"{world}: firm_id of the firms is 1 to n_firms",
                               np.array_equal(firms["firm_id"].to_numpy(), np.arange(1, settings["n_firms"] + 1))))
        parts_ids.append(exact(f"{world}: firm_id is the design run's",
                               np.array_equal(people["firm_id"].to_numpy(), design_people["firm_id"].to_numpy())))
        parts_ids.append(exact(f"{world}: headcount is the design run's",
                               np.array_equal(firms["headcount"].to_numpy(), design_firms["headcount"].to_numpy())))
        parts_ids.append(compare(f"{world}: book_value", firms["book_value"].to_numpy(), design_firms["book_value"].to_numpy()))
        parts_ids.append(compare(f"{world}: first_price", firms["first_price"].to_numpy(),
                                 design_firms["first_price"].to_numpy()))
        parts_wealth.append(compare(f"{world}: design_wealth_at_face", people["design_wealth_at_face"].to_numpy(),
                                    fresh[world]["design"]["wealth_at_face"]))
        parts_wealth.append(compare(f"{world}: design_wealth_at_cash_value", people["design_wealth_at_cash_value"].to_numpy(),
                                    fresh[world]["design"]["wealth_at_cash_value"]))
    parts_wealth.append(compare("our_points: design_wealth_at_face is the design run's",
                                run["people"]["our_points"]["design_wealth_at_face"].to_numpy(),
                                design_people["wealth_at_face"].to_numpy()))
    parts_wealth.append(compare("our_points: design_wealth_at_cash_value is the design run's",
                                run["people"]["our_points"]["design_wealth_at_cash_value"].to_numpy(),
                                design_people["wealth_at_cash_value"].to_numpy()))
    # rows: one row per check of this section
    rows = []
    # 4. same people and firms
    rows.append(combine("worlds", "same people and firms", parts_ids))
    # 5. points
    rows.append(combine("worlds", "points", [
        compare("equal_points: avg_points for everyone", run["people"]["equal_points"]["points"].to_numpy(),
                settings["avg_points"]),
        compare("our_points: the design run's points", run["people"]["our_points"]["points"].to_numpy(),
                design_people["points"].to_numpy())]))
    # 6. our design's wealth
    rows.append(combine("worlds", "our design's wealth", parts_wealth))
    return rows


def check_program(run, world):
    """Rows of the twelve program checks of one world, recomputed from its saved people, firms and results with the program's rules."""
    # section: the section label of this world
    section = f"program, {WORLD_LABELS[world]}"
    # people: the world's saved people table
    people = run["people"][world]
    # firms: the world's saved firms table
    firms = run["firms"][world]
    # program: the saved program settings
    program = run["program"]
    # settings: the saved design settings; both worlds share the seed, the people and cash_value
    settings = run["design_settings"]
    # saved: the world's two results rows
    saved = result_rows(run, world)
    # firm_id: the firm of each person, 0 for no firm
    firm_id = people["firm_id"].to_numpy()
    # points: each person's points (B_i)
    points = people["points"].to_numpy()
    # n_firms: firms in the pool
    n_firms = settings["n_firms"]
    # first_price: each firm's first price (p0_j)
    first_price = firms["first_price"].to_numpy()
    # auction_block: the share sold in each voucher auction (c_R)
    auction_block = program["auction_block"]
    # cash_value: the value of one unit of cash (lambda bar)
    cash_value = settings["cash_value"]
    # point_value: what a point is worth at first prices, sum_j p0_j / V (q*)
    point_value = first_price.sum() / points.sum()
    # rows: one row per check of this section
    rows = []
    # 7. closed subscription, rules 2 and 3
    # worker_points: the points of each firm's workers (V^W_j)
    worker_points = firm_totals(points, firm_id, n_firms)
    # face_value: all book value over all points (F)
    face_value = firms["book_value"].to_numpy().sum() / points.sum()
    # official_price: the official price of each insider block (gamma w_R K_j)
    official_price = program["price_over_book"] * program["insider_block"] * firms["book_value"].to_numpy()
    # needed_points: the points at face value that pay each official price
    needed_points = official_price / face_value
    # tender_share: the share of their points each firm's workers hand in, at most 1, 0 without workers (tau_j)
    tender_share = np.minimum(1.0, np.divide(needed_points, worker_points, out=np.zeros(n_firms), where=worker_points > 0))
    # points_tendered: each person's points handed in; index 0 is a placeholder 0 for outsiders
    points_tendered = np.concatenate([[0.0], tender_share])[firm_id] * points
    # cash_part: what is left of each official price for cash (C_j)
    cash_part = np.maximum(0.0, official_price - face_value * firm_totals(points_tendered, firm_id, n_firms))
    rows.append(combine(section, "closed subscription", [
        compare("worker_points", firms["worker_points"].to_numpy(), worker_points),
        compare("face_value as designed", saved["designed"]["face_value"], face_value),
        compare("face_value as it turned out", saved["turned_out"]["face_value"], face_value),
        compare("official_price", firms["official_price"].to_numpy(), official_price),
        compare("tender_share", firms["tender_share"].to_numpy(), tender_share),
        compare("lowest_tender_share", saved["designed"]["lowest_tender_share"], tender_share.min()),
        compare("points_tendered", people["points_tendered"].to_numpy(), points_tendered),
        compare("the results' points_tendered", saved["designed"]["points_tendered"], points_tendered.sum()),
        compare("cash_part", firms["cash_part"].to_numpy(), cash_part)]))
    # 8. voucher uses, rule 4
    # draws: the program's coins, redrawn from the seed
    draws = draw_voucher_program(settings["seed"], settings["n_people"])
    # chances: the outsiders' share of points and the chances to sell or to place points in the fund
    chances = make_use_chances(points, firm_id, program["sold_share"], program["fund_share"])
    # uses: what each outsider does with their points by their coin
    uses = make_voucher_uses(draws["use_coin"], firm_id, chances["sell_chance"], chances["fund_chance"])
    # voucher_use: the saved word for each person's use
    voucher_use = people["voucher_use"].to_numpy()
    rows.append(combine(section, "voucher uses", [
        exact("voucher_use is what the use coins give",
              np.array_equal(voucher_use, make_use_labels(firm_id, uses["sells"], uses["in_fund"]))),
        exact("workers counts the workers", saved["designed"]["workers"] == (firm_id > 0).sum()),
        exact("sellers counts the sellers", saved["designed"]["sellers"] == (voucher_use == "sells").sum()),
        exact("fund_holders counts the fund holders", saved["designed"]["fund_holders"] == (voucher_use == "fund").sum()),
        exact("direct_bidders counts the bidding outsiders", saved["designed"]["direct_bidders"] == (voucher_use == "bids").sum()),
        compare("outsider_share", saved["designed"]["outsider_share"], points[firm_id == 0].sum() / points.sum())]))
    # 9. where everyone bids, rules 3 to 5
    # home_firm: each person's home firm by their firm coin (H_i)
    home_firm = make_home_firms(draws["firm_coin"], firms[program["home_by"]].to_numpy())
    # bid_firm: a worker's own firm, a bidding outsider's home firm, 0 for everyone else
    bid_firm = np.where(firm_id > 0, firm_id, np.where(uses["bids"], home_firm, 0))
    # points_bid: a worker's points left after the subscription, a bidding outsider's points, 0 for everyone else (b_i)
    points_bid = np.where(firm_id > 0, points - points_tendered, np.where(uses["bids"], points, 0.0))
    rows.append(combine(section, "where everyone bids", [
        exact("bid_firm", np.array_equal(people["bid_firm"].to_numpy(), bid_firm)),
        compare("points_bid", people["points_bid"].to_numpy(), points_bid),
        compare("the results' points_bid_directly", saved["designed"]["points_bid_directly"], points_bid.sum())]))
    # 10. demand, rule 5
    # direct_demand: the points bid directly in each firm
    direct_demand = firm_totals(points_bid, bid_firm, n_firms)
    # pooled_share: each firm's share of the pooled weights
    pooled_share = firms[program["pooled_by"]].to_numpy() / firms[program["pooled_by"]].to_numpy().sum()
    # fund_points_total: all points placed in the fund
    fund_points_total = points[uses["in_fund"]].sum()
    # sold_points_total: all points sold for cash
    sold_points_total = points[uses["sells"]].sum()
    # fund_demand: the fund's points spread over the firms
    fund_demand = fund_points_total * pooled_share
    # bought_demand: the sold points spread over the firms
    bought_demand = sold_points_total * pooled_share
    # demand: all points bid in each firm (D_j)
    demand = direct_demand + fund_demand + bought_demand
    rows.append(combine(section, "demand", [
        compare("direct_demand", firms["direct_demand"].to_numpy(), direct_demand),
        compare("fund_demand", firms["fund_demand"].to_numpy(), fund_demand),
        compare("bought_demand", firms["bought_demand"].to_numpy(), bought_demand),
        compare("demand", firms["demand"].to_numpy(), demand),
        compare("the results' fund_points", saved["designed"]["fund_points"], fund_points_total),
        compare("the results' sold_points", saved["designed"]["sold_points"], sold_points_total)]))
    # 11. clearing, rule 5
    # value_per_point: the auction block at the first price over all points bid; 0 where nobody bids (v_j)
    value_per_point = np.divide(auction_block * first_price, demand, out=np.zeros(n_firms), where=demand > 0)
    # unsold: the auction block where nobody bids
    unsold = np.where(demand > 0, 0.0, auction_block)
    rows.append(combine(section, "clearing", [
        compare("value_per_point", firms["value_per_point"].to_numpy(), value_per_point),
        compare("point_price", firms["point_price"].to_numpy(), demand / auction_block),
        compare("unsold", firms["unsold"].to_numpy(), unsold),
        exact("the results' unsold_firms", saved["designed"]["unsold_firms"] == (unsold > 0).sum()),
        compare("the results' lowest_auction_value_per_point", saved["designed"]["lowest_auction_value_per_point"],
                value_per_point.min() / point_value),
        compare("the results' highest_auction_value_per_point", saved["designed"]["highest_auction_value_per_point"],
                value_per_point.max() / point_value)]))
    # 12. price of a point, rule 6
    # pooled_point_value: what a fund point is worth (h_R)
    pooled_point_value = (pooled_share * value_per_point).sum()
    # voucher_price: what a point sells for (q_R)
    voucher_price = pooled_point_value / max(1.0, cash_value)
    # parts_price: the parts of check 12, for both Russian runs
    parts_price = []
    for name, row in saved.items():
        parts_price.append(compare(f"pooled_point_value {name}", row["pooled_point_value"], pooled_point_value))
        parts_price.append(compare(f"voucher_price {name}", row["voucher_price"], voucher_price))
        parts_price.append(compare(f"discount_to_face {name}", row["discount_to_face"], 1 - voucher_price / face_value))
    rows.append(combine(section, "price of a point", parts_price))
    # 13. every point used once
    # sold_points: each seller's points, 0 for everyone else
    sold_points = np.where(voucher_use == "sells", points, 0.0)
    rows.append(combine(section, "every point used once", [
        compare("points tendered + points bid + fund points + sold points, person by person",
                people["points_tendered"].to_numpy() + people["points_bid"].to_numpy() + people["fund_points"].to_numpy()
                + sold_points, points),
        compare("the results' points_tendered + points_bid_directly + fund_points + sold_points",
                saved["designed"]["points_tendered"] + saved["designed"]["points_bid_directly"]
                + saved["designed"]["fund_points"] + saved["designed"]["sold_points"], points.sum())]))
    # 14. holdings, rules 3 to 8, as designed
    # designed: what everyone holds at insider_buy_share
    designed = expected_holdings(people, firms, program, program["insider_buy_share"], voucher_price, pooled_point_value,
                                 cash_value)
    rows.append(combine(section, "holdings", [
        compare("shares", people["shares"].to_numpy(), designed["shares"]),
        compare("fund_points", people["fund_points"].to_numpy(), designed["fund_points"]),
        compare("cash", people["cash"].to_numpy(), designed["cash"]),
        compare("wealth_at_face", people["wealth_at_face"].to_numpy(), designed["wealth_at_face"]),
        compare("wealth_at_cash_value", people["wealth_at_cash_value"].to_numpy(), designed["wealth_at_cash_value"]),
        compare("the results' insider_bought_points", saved["designed"]["insider_bought_points"],
                designed["insider_bought"].sum()),
        compare("the results' cash_paid_for_points", saved["designed"]["cash_paid_for_points"], designed["cash"].sum())]))
    # 15. as it turned out
    # turned_out: what everyone holds at turned_out_insider_buy_share
    turned_out = expected_holdings(people, firms, program, program["turned_out_insider_buy_share"], voucher_price,
                                   pooled_point_value, cash_value)
    rows.append(combine(section, "as it turned out", [
        compare("turned_out_shares", people["turned_out_shares"].to_numpy(), turned_out["shares"]),
        compare("turned_out_wealth_at_face", people["turned_out_wealth_at_face"].to_numpy(), turned_out["wealth_at_face"]),
        compare("turned_out_wealth_at_cash_value", people["turned_out_wealth_at_cash_value"].to_numpy(),
                turned_out["wealth_at_cash_value"]),
        compare("turned_out_workers_stake", firms["turned_out_workers_stake"].to_numpy(),
                firms["workers_stake"].to_numpy() - designed["firm_bought"] + turned_out["firm_bought"]),
        compare("turned_out_investors_stake", firms["turned_out_investors_stake"].to_numpy(),
                firms["investors_stake"].to_numpy() + designed["firm_bought"] - turned_out["firm_bought"]),
        compare("the results' insider_bought_points as it turned out", saved["turned_out"]["insider_bought_points"],
                turned_out["insider_bought"].sum())]))
    # others_stake: each firm's citizens', funds' and state's stakes, the same in both runs
    others_stake = firms["citizens_stake"].to_numpy() + firms["funds_stake"].to_numpy() + firms["state_stake"].to_numpy()
    # 16. every firm owned once
    rows.append(combine(section, "every firm owned once", [
        compare("the five stakes as designed add up to one",
                firms["investors_stake"].to_numpy() + firms["workers_stake"].to_numpy() + others_stake, 1.0),
        compare("the five stakes as it turned out add up to one",
                firms["turned_out_investors_stake"].to_numpy() + firms["turned_out_workers_stake"].to_numpy() + others_stake,
                1.0)]))
    # 17. wealth adds up
    # held: the people's stakes at first prices: the workers', the citizens' and the funds'
    held = ((firms["workers_stake"].to_numpy() + firms["citizens_stake"].to_numpy() + firms["funds_stake"].to_numpy())
            * first_price).sum()
    # cash_total: all cash the sellers got
    cash_total = people["cash"].to_numpy().sum()
    rows.append(combine(section, "wealth adds up", [
        compare("the sum of wealth_at_face is held + the sum of cash", people["wealth_at_face"].to_numpy().sum(),
                held + cash_total),
        compare("the sum of wealth_at_cash_value is held + cash_value * the sum of cash",
                people["wealth_at_cash_value"].to_numpy().sum(), held + cash_value * cash_total),
        compare("max(1, cash_value) * the sum of cash is the sum of bought_demand * value_per_point",
                max(1.0, cash_value) * cash_total,
                (firms["bought_demand"].to_numpy() * firms["value_per_point"].to_numpy()).sum())]))
    # 18. closed forms
    rows.append(check_closed_forms(section, people, firms, program, saved, cash_value))
    return rows


def check_closed_forms(section, people, firms, program, saved, cash_value):
    """The row of the closed forms check: the workers' value per point at face, the outsiders' and everyone's at cash value, where every point is spent and sold at value."""
    # firm_id: the firm of each person, 0 for no firm
    firm_id = people["firm_id"].to_numpy()
    # points: each person's points (B_i)
    points = people["points"].to_numpy()
    # workers: True for each worker
    workers = firm_id > 0
    # outsiders: True for each outsider
    outsiders = firm_id == 0
    if np.any(firms["tender_share"].to_numpy() < 1):
        return skipped(section, "closed forms", "a tender_share is below 1")
    if np.any(firms["unsold"].to_numpy() > 0):
        return skipped(section, "closed forms", "a firm is unsold")
    if workers.sum() == 0 or outsiders.sum() == 0:
        return skipped(section, "closed forms", "the workers or the outsiders are an empty group")
    if program["insider_buy_share"] > 0:
        return skipped(section, "closed forms", "insider_buy_share is above 0")
    if cash_value < 1:
        return skipped(section, "closed forms", "cash_value is below 1")
    # point_value: the saved value of a point (q*)
    point_value = saved["designed"]["point_value"]
    # outsider_share: the outsiders' share of all points (o)
    outsider_share = points[outsiders].sum() / points.sum()
    return combine(section, "closed forms", [
        compare("workers' value per point at face is insider_block / (1 - o)",
                people["wealth_at_face"].to_numpy()[workers].sum() / (point_value * points[workers].sum()),
                program["insider_block"] / (1 - outsider_share)),
        compare("outsiders' value per point at cash value is auction_block / o",
                people["wealth_at_cash_value"].to_numpy()[outsiders].sum() / (point_value * points[outsiders].sum()),
                program["auction_block"] / outsider_share),
        compare("everyone's value per point at cash value is insider_block + auction_block",
                people["wealth_at_cash_value"].to_numpy().sum() / (point_value * points.sum()),
                program["insider_block"] + program["auction_block"])])


def check_code(run, fresh):
    """Rows of the code checks: each saved people and firms table is what the code gives on the fresh world."""
    # rows: one row per check of this section
    rows = []
    # 19 to 22. people and firms of each world
    for world in WORLDS:
        rows.append(combine("code", f"people, {WORLD_LABELS[world]}", [
            compare_table("columns that differ", run["people"][world], make_people_table(fresh[world]))]))
        rows.append(combine("code", f"firms, {WORLD_LABELS[world]}", [
            compare_table("columns that differ", run["firms"][world], make_firms_table(fresh[world]))]))
    return rows


def check_measures(run, fresh, world_settings):
    """Rows of the measure checks: every saved table is the one built again from the fresh worlds, and the variants and seeds hold their runs."""
    # program: the saved program settings
    program = run["program"]
    # comparison: the saved comparison table
    comparison = run["comparison"]
    # variants: the saved variants table
    variants = run["variants"]
    # seeds: the saved seeds table
    seeds = run["seeds"]
    # measure_names: the 37 measures, in the comparison table's order
    measure_names = list(comparison.columns[2:])
    # rows: one row per check of this section
    rows = []
    # 23. comparison
    rows.append(combine("measures", "comparison", [
        compare_table("columns that differ", comparison, make_comparison_table(fresh))]))
    # 24. results
    rows.append(combine("measures", "results", [
        compare_table("columns that differ", run["results"], make_results_table(fresh))]))
    # 25. groups
    rows.append(combine("measures", "groups", [
        compare_table("columns that differ", run["groups"], make_groups_table(fresh))]))
    # 26. variants
    rows.append(combine("measures", "variants", [
        compare_table("columns that differ", variants, make_variants_table(fresh, world_settings, program))]))
    # 27. variants hold the two Russian runs
    # parts_variants: the parts of check 27
    parts_variants = []
    for world in WORLDS:
        for variant, system in [("as_designed", "russia_as_designed"), ("as_it_turned_out", "russia_as_it_turned_out")]:
            # variant_row: the variant's 37 measures
            variant_row = variants[(variants["world"] == world) & (variants["variant"] == variant)][measure_names]
            # comparison_row: the comparison's row of the same run
            comparison_row = comparison[(comparison["world"] == world) & (comparison["system"] == system)][measure_names]
            parts_variants.append(compare(f"{world} {variant}", variant_row.to_numpy(), comparison_row.to_numpy()))
    rows.append(combine("measures", "variants hold the two Russian runs", parts_variants))
    # 28. seeds
    # n_seeds: seeds in the averages
    n_seeds = program["n_seeds"]
    # per_seed: rows of one seed, one per world and system
    per_seed = len(WORLDS) * len(SYSTEMS)
    # first_rows: the first seed built again with run_world
    first_rows = pd.DataFrame(make_seed_rows(world_settings, program, 1))
    # last_rows: the last seed built again with run_world
    last_rows = pd.DataFrame(make_seed_rows(world_settings, program, n_seeds))
    rows.append(combine("measures", "seeds", [
        exact("the rows are seed 1 to n_seeds, each world and system once, in order",
              len(seeds) == n_seeds * per_seed
              and np.array_equal(seeds["seed"].to_numpy(), np.repeat(np.arange(1, n_seeds + 1), per_seed))
              and np.array_equal(seeds["world"].to_numpy(), np.tile(np.repeat(WORLDS, len(SYSTEMS)), n_seeds))
              and np.array_equal(seeds["system"].to_numpy(), np.tile(SYSTEMS, n_seeds * len(WORLDS)))),
        compare_table("the first seed built again, columns that differ",
                      seeds[seeds["seed"] == 1].reset_index(drop=True), first_rows),
        compare_table("the last seed built again, columns that differ",
                      seeds[seeds["seed"] == n_seeds].reset_index(drop=True), last_rows)]))
    return rows


def main(arguments):
    """Exit code of a check of the Russian run folder named in arguments: 0 when every check passes, 1 when any fails, 2 without a folder."""
    if len(arguments) == 0:
        print("usage: venv/bin/python -m russia_program.check_russia runs/run_01_russia")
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
    # run: the Russian run's files
    run = load_russia_run(folder, prefix)
    # root: the repo root, the folder above this one
    root = Path(__file__).resolve().parents[1]
    # design_run_number: the number of the design run the Russian run mirrors
    design_run_number = run["program"]["design_run_number"]
    # design_run: the design run, read back
    design_run = load_run(root / "runs" / f"run_{design_run_number:02d}", f"{design_run_number}_")
    # world_settings: the settings of each world, from the saved design settings
    world_settings = make_world_settings(run["design_settings"])
    # fresh: both worlds run again from the saved settings
    fresh = {}
    for world in WORLDS:
        fresh[world] = run_world(world_settings[world], run["program"])
    print(f"Checking {folder}: design run {design_run_number}, {len(run['design_settings'])} design settings and "
          f"{len(run['program'])} program settings")
    # rows: every check's row, section by section
    rows = check_inputs(run, design_run, fresh) + check_worlds(run, design_run, fresh)
    for world in WORLDS:
        rows = rows + check_program(run, world)
    rows = rows + check_code(run, fresh) + check_measures(run, fresh, world_settings)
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
