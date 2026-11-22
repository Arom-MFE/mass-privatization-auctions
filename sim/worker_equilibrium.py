"""The round 2 benchmark and analysis: each firm's demand curve and its equilibrium crowding, and the run judged against them; it changes nothing the run does."""

import numpy as np
import pandas as pd

from sim.worker_auction import firm_totals, make_points_bought, make_points_bid, clear_worker_auction


def make_crowding_grid(top_up_ratio, curve_points):
    """Crowdings each demand curve is traced at, evenly spaced from 1 to 1 + top_up_ratio (k from 1 to 1 + mu)."""
    if curve_points < 2 or curve_points != int(curve_points):
        raise ValueError(f"curve_points must be a whole number of at least 2, not {curve_points}")
    # With no top-up the bids can never pass the floor, so the only crowding is 1
    if top_up_ratio == 0:
        return np.array([1.0])
    return np.linspace(1, 1 + top_up_ratio, int(curve_points))


def make_demand_at(crowding_by_firm, worker_value, floor_value_per_point, firm_id, cash, point_value, cash_value,
                   exchange_open, joins, usable_points, n_firms):
    """Points bid and buyers in each firm when its joiners plan for that firm's crowding, by round 2's buy rule (the paper's D_j(k))."""
    if len(crowding_by_firm) != n_firms:
        raise ValueError(f"{len(crowding_by_firm)} crowdings given for {n_firms} firms")
    if not np.all(crowding_by_firm >= 1):
        raise ValueError(f"every crowding must be at least 1, not {np.min(crowding_by_firm)}")
    # own_crowding: the crowding each person's firm plans for; firm ids start at 1, so index 0 is a placeholder for outsiders, who never buy
    own_crowding = np.concatenate([[1.0], crowding_by_firm])[firm_id]
    # points_bought: points each joiner buys when planning for their firm's crowding, by round 2's own rule (e_i)
    points_bought = make_points_bought(worker_value, floor_value_per_point, firm_id, cash, point_value, cash_value,
                                       own_crowding, exchange_open)
    # points_bid: each joiner's usable points plus the points they bought; 0 for everyone else (b_i)
    points_bid = make_points_bid(joins, usable_points, points_bought)
    # buys: 1 for each person who buys points, 0 for everyone else
    buys = (points_bought > 0).astype(int)
    # demand: all points bid for each firm's worker block, in firm_id order (D_j(k))
    demand = firm_totals(points_bid, firm_id, n_firms)
    # buyers: joiners who buy points in each firm, in firm_id order
    buyers = firm_totals(buys, firm_id, n_firms).astype(int)
    return {"demand": demand, "buyers": buyers}


def make_demand_curves(crowding_grid, worker_value, floor_value_per_point, firm_id, cash, point_value, cash_value,
                       exchange_open, joins, usable_points, floor_points, worker_block, n_firms):
    """Each firm's demand curve: buyers, points bid, demand over the floor, shares wanted and unsold at every crowding (D_j(k), x_j(k))."""
    # curves: one table per crowding of the grid, every firm planning for that crowding
    curves = []
    # Trace every firm's curve one crowding at a time
    for crowding in crowding_grid:
        # demand_at: points bid and buyers in each firm when every firm plans for this crowding
        demand_at = make_demand_at(np.full(n_firms, crowding), worker_value, floor_value_per_point, firm_id, cash,
                                   point_value, cash_value, exchange_open, joins, usable_points, n_firms)
        # demand_over_floor: points bid over the floor; 0 for a firm whose workers hold no usable points (D_j(k) / V^U_j)
        demand_over_floor = np.divide(demand_at["demand"], floor_points, out=np.zeros(n_firms), where=floor_points > 0)
        # shares_wanted: share of the worker block the bids take at crowding times the floor price (x_j(k))
        shares_wanted = demand_over_floor / crowding
        # unsold: share of the firm the worker block leaves to the fund with these bids, 0 once they reach the floor
        unsold = worker_block * (1 - np.minimum(1.0, demand_over_floor))
        # One row per firm at this crowding
        curves.append(pd.DataFrame({"firm_id": np.arange(1, n_firms + 1), "crowding": crowding,
                                    "buyers": demand_at["buyers"], "points_bid": demand_at["demand"],
                                    "demand_over_floor": demand_over_floor, "shares_wanted": shares_wanted,
                                    "unsold": unsold}))
    # One row per firm and crowding: firm 1's curve first, each curve from crowding 1 up
    return pd.concat(curves).sort_values(["firm_id", "crowding"], kind="stable", ignore_index=True)


def make_demand_curves_all(demand_curves, floor_points):
    """The demand curve of all firms together, every firm planning for the same crowding (the sum of D_j(k) over firms)."""
    # totals: buyers, points bid and unsold added up over the firms, one row per crowding, rising
    totals = demand_curves.groupby("crowding")[["buyers", "points_bid", "unsold"]].sum()
    # sold_out: 1 for each firm and crowding whose bids reach the floor; a Series of its own, so demand_curves stays as it is
    sold_out = (demand_curves["demand_over_floor"] >= 1).astype(int)
    # n_sold_out: firms whose bids reach their floor at each crowding, rising
    n_sold_out = sold_out.groupby(demand_curves["crowding"]).sum()
    # crowding: the crowdings of the grid, rising
    crowding = totals.index.to_numpy()
    # total_floor: all firms' floors together, the floor of the whole pool
    total_floor = floor_points.sum()
    # demand_over_floor: all points bid over all floors; 0 when no firm has a floor
    demand_over_floor = np.divide(totals["points_bid"].to_numpy(), total_floor, out=np.zeros(len(crowding)),
                                  where=total_floor > 0)
    # shares_wanted: share of all worker blocks the bids take at crowding times the floor prices
    shares_wanted = demand_over_floor / crowding
    return pd.DataFrame({"crowding": crowding, "buyers": totals["buyers"].to_numpy(),
                         "points_bid": totals["points_bid"].to_numpy(), "demand_over_floor": demand_over_floor,
                         "shares_wanted": shares_wanted, "n_sold_out": n_sold_out.to_numpy(),
                         "unsold": totals["unsold"].to_numpy()})


def find_equilibrium_crowding(worker_value, floor_value_per_point, firm_id, cash, point_value, cash_value,
                              exchange_open, joins, usable_points, floor_points, n_firms, equilibrium_halvings):
    """Each firm's equilibrium crowding: the highest k whose bids produce a crowding of at least k, found by halving (the paper's k*_j)."""
    if equilibrium_halvings < 1 or equilibrium_halvings != int(equilibrium_halvings):
        raise ValueError(f"equilibrium_halvings must be a whole number of at least 1, not {equilibrium_halvings}")
    # demand_at_one: points bid in each firm when its joiners plan for crowding 1, the most points any plan brings (D_j(1))
    demand_at_one = make_demand_at(np.ones(n_firms), worker_value, floor_value_per_point, firm_id, cash, point_value,
                                   cash_value, exchange_open, joins, usable_points, n_firms)["demand"]
    # low: a crowding each firm's bids are known to reach; every firm reaches 1
    low = np.ones(n_firms)
    # high: the crowding the bids at crowding 1 produce; no plan produces more, so k*_j lies at or below it
    high = np.maximum(1.0, np.divide(demand_at_one, floor_points, out=np.zeros(n_firms), where=floor_points > 0))
    # Each halving keeps the half of [low, high] where the crowding planned for meets the crowding produced
    for halving in range(int(equilibrium_halvings)):
        # middle: the crowding halfway between low and high in each firm
        middle = (low + high) / 2
        # demand_middle: points bid in each firm when its joiners plan for middle (D_j(middle))
        demand_middle = make_demand_at(middle, worker_value, floor_value_per_point, firm_id, cash, point_value,
                                       cash_value, exchange_open, joins, usable_points, n_firms)["demand"]
        # produced: the crowding those bids produce, at least 1 (K_j(middle))
        produced = np.maximum(1.0, np.divide(demand_middle, floor_points, out=np.zeros(n_firms), where=floor_points > 0))
        # reached: True for each firm whose bids at middle produce at least middle
        reached = produced >= middle
        # low moves up to middle where it is reached, high moves down to middle where it is not
        low = np.where(reached, middle, low)
        high = np.where(reached, high, middle)
    return low


def compare_with_equilibrium(worker_value, floor_value_per_point, firm_id, cash, point_value, cash_value,
                             exchange_open, points_bought, crowding, equilibrium_crowding):
    """Each person's round 2 buy choice against the equilibrium: points bought there, who chose wrong, value lost and buyers' surplus (e*_i)."""
    if len(crowding) != len(floor_value_per_point):
        raise ValueError(f"{len(crowding)} crowdings given for {len(floor_value_per_point)} firms")
    if len(equilibrium_crowding) != len(floor_value_per_point):
        raise ValueError(f"{len(equilibrium_crowding)} equilibrium crowdings given for {len(floor_value_per_point)} firms")
    if not np.all(crowding >= 1):
        raise ValueError(f"every crowding must be at least 1, not {np.min(crowding)}")
    if not np.all(equilibrium_crowding >= 1):
        raise ValueError(f"every equilibrium crowding must be at least 1, not {np.min(equilibrium_crowding)}")
    # own_floor_value: the floor value per point of each person's firm; firm ids start at 1, so index 0 gives outsiders 0
    own_floor_value = np.concatenate([[0.0], floor_value_per_point])[firm_id]
    # own_crowding: the run's crowding of each person's firm; index 0 is a placeholder for outsiders, who never buy (k_j)
    own_crowding = np.concatenate([[1.0], crowding])[firm_id]
    # own_equilibrium_crowding: the equilibrium crowding of each person's firm; index 0 is a placeholder for outsiders (k*_j)
    own_equilibrium_crowding = np.concatenate([[1.0], equilibrium_crowding])[firm_id]
    # equilibrium_points_bought: points each joiner buys when planning for their firm's k*_j, by round 2's own rule (e*_i)
    equilibrium_points_bought = make_points_bought(worker_value, floor_value_per_point, firm_id, cash, point_value,
                                                   cash_value, own_equilibrium_crowding, exchange_open)
    # gain_per_point: a bought point's share at the run's crowding less its cash, theta_i v_j / k_j - lambda q*; the buy rule's products in its order, so its sign is the rule's choice
    gain_per_point = (worker_value * own_floor_value - cash_value * own_crowding * point_value) / own_crowding
    # equilibrium_gain_per_point: the same at the equilibrium crowding, theta_i v_j / k*_j - lambda q*; at least 0 exactly where the rule buys at k*_j
    equilibrium_gain_per_point = ((worker_value * own_floor_value - cash_value * own_equilibrium_crowding * point_value)
                                  / own_equilibrium_crowding)
    # cautious: True for each person who buys in equilibrium but did not buy in the run
    cautious = (equilibrium_points_bought > 0) & (points_bought == 0)
    # eager: True for each person who bought in the run but does not buy in equilibrium
    eager = (points_bought > 0) & (equilibrium_points_bought == 0)
    # value_lost: the gain a too cautious joiner passed up and the loss a too eager buyer took, both at k*_j; 0 for everyone else
    value_lost = np.where(cautious, equilibrium_points_bought * equilibrium_gain_per_point,
                          np.where(eager, points_bought * -equilibrium_gain_per_point, 0.0))
    # buyer_surplus: what each run buyer's bought points are worth over their cash at the run's crowding; 0 for everyone else
    buyer_surplus = np.where(points_bought > 0, points_bought * gain_per_point, 0.0)
    # equilibrium_buyer_surplus: the same for each equilibrium buyer at the equilibrium crowding; 0 for everyone else
    equilibrium_buyer_surplus = np.where(equilibrium_points_bought > 0,
                                         equilibrium_points_bought * equilibrium_gain_per_point, 0.0)
    return {"equilibrium_points_bought": equilibrium_points_bought, "too_cautious": cautious.astype(int),
            "too_eager": eager.astype(int), "value_lost": value_lost, "buyer_surplus": buyer_surplus,
            "equilibrium_buyer_surplus": equilibrium_buyer_surplus}


def make_net_value(worker_value, first_price, firm_id, shares, points_bought, point_value, cash_value):
    """Each person's net value from round 2: the shares they got at their own value less the cash they paid (theta_i p0_j x_i - lambda q* e_i)."""
    # own_first_price: the first price of each person's firm; firm ids start at 1, so index 0 gives outsiders 0
    own_first_price = np.concatenate([[0.0], first_price])[firm_id]
    # Non-joiners and outsiders have value 0, no shares and no points bought, so theirs is 0
    return worker_value * own_first_price * shares - cash_value * point_value * points_bought


def make_plan_curve(crowding_grid, worker_value, floor_value_per_point, firm_id, cash, point_value, cash_value,
                    exchange_open, joins, usable_points, floor_points, worker_block, equilibrium_crowding, n_firms):
    """Round 2 run again with every worker planning for each crowding of the grid in place of k hat, judged against the equilibrium: one row per plan."""
    if not np.all(crowding_grid >= 1):
        raise ValueError(f"every planned crowding must be at least 1, not {np.min(crowding_grid)}")
    # rows: one row of totals per planned crowding, in grid order
    rows = []
    # Run round 2 once for each planned crowding of the grid
    for planned_crowding in crowding_grid:
        # points_bought: points each joiner buys when every worker plans for this crowding (e_i)
        points_bought = make_points_bought(worker_value, floor_value_per_point, firm_id, cash, point_value, cash_value,
                                           planned_crowding, exchange_open)
        # points_bid: each joiner's usable points plus the points they bought; 0 for everyone else (b_i)
        points_bid = make_points_bid(joins, usable_points, points_bought)
        # demand: all points bid for each firm's worker block, in firm_id order (D_j)
        demand = firm_totals(points_bid, firm_id, n_firms)
        # clearing: each firm's price, crowding and unsold share with these bids (pi^W_j, k_j, u^W_j)
        clearing = clear_worker_auction(demand, floor_points, worker_block)
        # comparison: these buy choices judged against the equilibrium, at the crowding the clearing gives
        comparison = compare_with_equilibrium(worker_value, floor_value_per_point, firm_id, cash, point_value, cash_value,
                                              exchange_open, points_bought, clearing["crowding"], equilibrium_crowding)
        # One row of totals over everyone or every firm
        rows.append({"planned_crowding": planned_crowding, "buyers": int((points_bought > 0).sum()),
                     "too_cautious": int(comparison["too_cautious"].sum()),
                     "too_eager": int(comparison["too_eager"].sum()), "value_lost": comparison["value_lost"].sum(),
                     "buyer_surplus": comparison["buyer_surplus"].sum(), "unsold": clearing["unsold_round2"].sum()})
    return pd.DataFrame(rows)
