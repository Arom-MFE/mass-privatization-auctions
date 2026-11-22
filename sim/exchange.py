"""The exchange, points for cash at one fixed rate: the lock, the split of every person's points after round 1, the value of a point and the settlement after round 2."""

import numpy as np


def check_lock(locked_share, fund_block):
    """Stops the run unless the lock fits inside the fund block: locked_share between 0 and fund_block (0 <= phi <= s)."""
    if not 0 <= locked_share <= fund_block:
        raise ValueError(f"locked_share ({locked_share}) must be between 0 and fund_block ({fund_block}), "
                         f"since the locked points stay in the fund")


def split_points(points, cash_block, locked_share):
    """Locked and usable points of each person after round 1, which used cash_block of every point (the paper's phi B_i and (1 - a - phi) B_i)."""
    if not 0 <= locked_share < 1 - cash_block:
        raise ValueError(f"locked_share must be at least 0 and below 1 - cash_block ({1 - cash_block}), not {locked_share}")
    # round1_points: each person's points used up by round 1, sold with the cash block for cash (the paper's a B_i)
    round1_points = cash_block * points
    # locked_points: each person's points locked in the fund, never bid in round 2 (the paper's phi B_i)
    locked_points = locked_share * points
    # usable_points: what is left, a difference, so the three parts add back to the points up to the last digit (the paper's (1 - a - phi) B_i)
    usable_points = points - round1_points - locked_points
    return {"locked_points": locked_points, "usable_points": usable_points}


def make_point_value(total_cash_paid, cash_block, total_points):
    """Value of a point: round 1's price per point, the cash it raised over the cash_block of every point it used up (the paper's q*)."""
    return total_cash_paid / (cash_block * total_points)


def make_usable_point_value(total_first_price, cash_block, locked_share, total_usable_points):
    """Value of a point seen from the usable points: every block but the cash block, less the lock, at first prices, per usable point."""
    return (1 - cash_block - locked_share) * total_first_price / total_usable_points


def check_point_value(point_value, usable_point_value):
    """Stops the run unless the two formulas for the value of a point agree, so every point has one price."""
    if not np.isclose(point_value, usable_point_value):
        raise ValueError(f"the value of a point differs between round 1 ({point_value}) and the usable points ({usable_point_value})")


def settle_exchange(points_bought, locked_points, points_after_round2, cash_after_round2, point_value):
    """The settlement after round 2: everyone who bought no points gives up the same share of the points they hold, for point_value each (the paper's f, u_i and m_i)."""
    if not len(locked_points) == len(points_after_round2) == len(cash_after_round2) == len(points_bought):
        raise ValueError(f"every array needs one value per person, not {len(points_bought)} points bought, {len(locked_points)} locked, "
                         f"{len(points_after_round2)} held after round 2 and {len(cash_after_round2)} cash")
    # held_points: every point each person still holds when round 2 closes, locked and usable; points bid are not held (u0_i)
    held_points = locked_points + points_after_round2
    # sellers: True for everyone who bought no points: outsiders, workers who did not join and joiners who did not buy; buyers never sell
    sellers = points_bought == 0
    # total_bought: all points bought on the exchange in round 2 (X^W)
    total_bought = points_bought.sum()
    # sellers_points: all points the sellers hold
    sellers_points = held_points[sellers].sum()
    if total_bought > sellers_points:
        raise ValueError(f"round 2's buyers bought {total_bought:,.4f} points, more than the {sellers_points:,.4f} points everyone else holds")
    # sold_share: the same share of their held points every seller gives up; 0 when nobody bought, with no division then (f)
    if total_bought == 0:
        sold_share = 0.0
    else:
        sold_share = total_bought / sellers_points
    # fund_points: the points each person holds in the fund after the settlement; a buyer keeps their locked points whole (u_i)
    fund_points = np.where(sellers, (1 - sold_share) * held_points, held_points)
    # cash_received: what each seller gets for the points they give up, at point_value; 0 for every buyer
    cash_received = np.where(sellers, sold_share * held_points * point_value, 0.0)
    # cash_after_settlement: the cash each person holds after the settlement (m_i)
    cash_after_settlement = cash_after_round2 + cash_received
    return {"sold_share": sold_share, "fund_points": fund_points, "cash_after_settlement": cash_after_settlement}
