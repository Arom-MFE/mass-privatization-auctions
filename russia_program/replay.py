"""The world and our design replayed from sim's functions, in the notebook's order; no new logic."""

import sim.world
from sim.world import draw_world, make_points, count_insiders, make_headcounts, make_book_values, assign_workers
from sim.cash_auction import draw_cash_auction, make_reserves, make_bids, top_values, make_cash_paid, make_first_prices
from sim.payout import check_split, split_cash, make_payout_per_point, make_payouts
from sim.exchange import check_lock, split_points, make_point_value, settle_exchange
from sim.worker_auction import (draw_worker_auction, make_joins, make_worker_values, firm_totals, make_floor_values,
                                make_top_up_ratio, make_planned_crowding, make_points_bought, make_points_bid,
                                clear_worker_auction, make_worker_shares, make_ledger_round2, add_to_fund)
from sim.outcomes import make_fund_point_value, make_wealth


def replay_world(settings):
    """The world of part 1 and round 1's prices by name: points, firms, who works where, book values, first prices and the value of a point (q*)."""
    # draws: every random number of part 1
    draws = draw_world(settings["seed"], settings["n_people"], settings["n_firms"])
    # points: each person's points at issue (B_i)
    points = make_points(draws["z_points"], settings["sigma_points"], settings["avg_points"])
    # n_insiders: people who work in a firm of the pool (N_W)
    n_insiders = count_insiders(settings["n_people"], settings["insider_share"])
    # headcount: workers of each firm (L_j)
    headcount = make_headcounts(draws["z_headcount"], settings["sigma_headcount"], n_insiders, settings["min_headcount"])
    # book_value: book value of each firm (K_j)
    book_value = make_book_values(draws["z_book"], headcount, settings["avg_book_per_worker"], settings["sigma_book"])
    # firm_id: the firm of each person, 0 for no firm
    firm_id = assign_workers(draws["shuffle"], headcount, settings["n_people"])
    # auction_draws: every random number of round 1
    auction_draws = draw_cash_auction(settings["seed"], settings["n_firms"], settings["min_investors"],
                                      settings["avg_investors"])
    # reserve: the reserve of each firm's cash block (a K_j)
    reserve = make_reserves(book_value, settings["cash_block"])
    # bids: one row per investor
    bids = make_bids(auction_draws["n_investors"], auction_draws["z_values"], reserve, settings["sigma_investor"])
    # top_value: the winner's value in each firm (v_(1))
    top_value = top_values(bids, settings["n_firms"])
    # cash_paid: the cash each firm's winner pays (P_j)
    cash_paid = make_cash_paid(bids, reserve)
    # first_price: each whole firm at the price paid for its cash block (p0_j)
    first_price = make_first_prices(cash_paid, settings["cash_block"])
    # total_points: all points issued (V)
    total_points = points.sum()
    # worker_points: the points of each firm's workers together (V^W_j)
    worker_points = sim.world.worker_points(points, firm_id, settings["n_firms"])
    # n_investors: investors bidding for each firm's cash block (n_j)
    n_investors = auction_draws["n_investors"]
    # point_value: round 1's price per point (q*)
    point_value = make_point_value(cash_paid.sum(), settings["cash_block"], points.sum())
    return {"points": points, "total_points": total_points, "n_insiders": n_insiders, "headcount": headcount,
            "book_value": book_value, "firm_id": firm_id, "worker_points": worker_points, "n_investors": n_investors,
            "reserve": reserve, "top_value": top_value, "cash_paid": cash_paid, "first_price": first_price,
            "point_value": point_value}


def replay_design(world, settings):
    """Our design on the world by name: the payout, round 2, the settlement and what everyone ends with (w_i and w^lambda_i)."""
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
    # planned_crowding: the crowding every worker plans for (k hat)
    planned_crowding = make_planned_crowding(settings["join_chance"], top_up_ratio, settings["exchange_round2"])
    # points_bought: points each person buys on the exchange (e_i)
    points_bought = make_points_bought(worker_value, floor_value_per_point, firm_id, cash_after_round1, point_value,
                                       settings["cash_value"], planned_crowding, settings["exchange_round2"])
    # points_bid: points each person bids in round 2 (b_i)
    points_bid = make_points_bid(joins, point_split["usable_points"], points_bought)
    # demand: all points bid in each firm (D_j)
    demand = firm_totals(points_bid, firm_id, n_firms)
    # clearing: each firm's worker price, crowding and unsold share
    clearing = clear_worker_auction(demand, floor_points, settings["worker_block"])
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
