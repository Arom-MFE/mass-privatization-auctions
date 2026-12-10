"""The sizes of the blocks: the deal the worker block gives, which blocks fill, and what workers and outsiders end with."""

import numpy as np

from sim.worker_auction import firm_totals
from sim.outcomes import divide_or_nan


def make_workers_points_share(points, firm_id):
    """Share of all points the workers of the pool hold, their points over everyone's (psi); exactly 1 with no outsiders and 0 with no workers."""
    if points.sum() <= 0:
        raise ValueError(f"the points must add up to more than 0, not {points.sum()}")
    return points[firm_id > 0].sum() / points.sum()


def make_no_gift_block(cash_block, locked_share, workers_points_share):
    """The no-gift block: the share of every firm the workers' usable points are worth at point_value, (1 - a - phi) psi."""
    return (1 - cash_block - locked_share) * workers_points_share


def make_worker_deal(worker_block, no_gift_block):
    """The deal: what a usable point buys at the floor over its exchange value, firms weighted by their floors, w over the no-gift block (delta); nan without workers."""
    return divide_or_nan(worker_block, no_gift_block)


def make_block_for_deal(worker_deal, no_gift_block):
    """The worker block that gives a deal, the deal times the no-gift block: the block rule (w = delta (1 - a - phi) psi)."""
    return worker_deal * no_gift_block


def make_turnout_floor(top_up_ratio):
    """Lowest share of a firm's usable points that must join for its block to sell out, 1 / (1 + mu)."""
    return 1 / (1 + top_up_ratio)


def make_buying_needed(turnout, top_up_ratio):
    """Share of the joiners' usable points that must buy for a block to sell out at this turnout, (1 - eta) / (eta mu); above 1 when it cannot sell out, nan when nobody can buy."""
    # A full turnout fills the block with nobody buying
    if turnout >= 1:
        return 0.0
    return divide_or_nan(1 - turnout, turnout * top_up_ratio)


def make_fill_shares(joins, points_bought, usable_points, firm_id, n_firms):
    """Each firm's turnout and buying in points, one value per firm: joiners_points_share and buyers_points_share (eta_j and epsilon_j)."""
    # floor_points: the usable points of each firm's workers (V^U_j)
    floor_points = firm_totals(usable_points, firm_id, n_firms)
    # joiners_points: the usable points of each firm's joiners
    joiners_points = firm_totals(np.where(joins == 1, usable_points, 0.0), firm_id, n_firms)
    # buyers_points: the usable points of each firm's buyers
    buyers_points = firm_totals(np.where(points_bought > 0, usable_points, 0.0), firm_id, n_firms)
    # joiners_points_share: the joiners' share of the firm's usable points, 0 for a firm with none (eta_j)
    joiners_points_share = np.divide(joiners_points, floor_points, out=np.zeros(n_firms), where=floor_points > 0)
    # buyers_points_share: the buyers' share of the joiners' usable points, 0 where nobody joins (epsilon_j)
    buyers_points_share = np.divide(buyers_points, joiners_points, out=np.zeros(n_firms), where=joiners_points > 0)
    return {"joiners_points_share": joiners_points_share, "buyers_points_share": buyers_points_share}


def make_demand_over_floor(joiners_points_share, buyers_points_share, top_up_ratio):
    """Points bid over the floor in each firm from its two shares, eta_j (1 + mu epsilon_j): the crowding split."""
    return joiners_points_share * (1 + top_up_ratio * buyers_points_share)


def make_max_sold_share(payout_share, cash_block, workers_points_share):
    """The most any seller can be asked to give up, every worker buying and only outsiders selling, lambda_C a psi / ((1 - a)(1 - psi)); nan without outsiders."""
    return divide_or_nan(payout_share * cash_block * workers_points_share, (1 - cash_block) * (1 - workers_points_share))


def make_work_groups(firm_id):
    """True/False arrays of the two groups by where people work, one value per person: workers and outsiders."""
    return {"workers": firm_id > 0, "outsiders": firm_id == 0}


def make_frontier(avg_value_per_point, workers_points_share, workers_over_outsiders):
    """An outsider's value per point on the frontier, r bar / (1 + psi (R - 1)); nan when the premium does not exist."""
    return divide_or_nan(avg_value_per_point, 1 + workers_points_share * (workers_over_outsiders - 1))


def make_floor_benchmark(cash_block, worker_block, locked_share, payout_share, workers_points_share):
    """The floor benchmark by name, every worker joining and nobody buying, cash at face: a fund point over point_value, the outsiders' and the workers' value per point and the workers' premium."""
    # no_gift_block: the worker block whose floor price is its first-price value
    no_gift_block = make_no_gift_block(cash_block, locked_share, workers_points_share)
    # fund_point_over_point_value: the fund's 1 - a - w of every firm over the points left in it (h / q*)
    fund_point_over_point_value = divide_or_nan(1 - cash_block - worker_block, 1 - cash_block - no_gift_block)
    # cash_per_point: the payout over point_value (lambda_C a)
    cash_per_point = payout_share * cash_block
    # outsiders_value_per_point: the payout plus 1 - a fund points
    outsiders_value_per_point = cash_per_point + (1 - cash_block) * fund_point_over_point_value
    # workers_value_per_point: the payout, the worker blocks over the workers' points, and the locked points in the fund
    workers_value_per_point = (cash_per_point + divide_or_nan(worker_block, workers_points_share)
                               + locked_share * fund_point_over_point_value)
    return {"fund_point_over_point_value": fund_point_over_point_value,
            "outsiders_value_per_point": outsiders_value_per_point,
            "workers_value_per_point": workers_value_per_point,
            "workers_over_outsiders": divide_or_nan(workers_value_per_point, outsiders_value_per_point)}
