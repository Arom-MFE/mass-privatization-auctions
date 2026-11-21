"""Round 2 of the simulation: the worker auction for every firm's worker block."""

import numpy as np

from sim.streams import make_stream


def draw_worker_auction(seed, n_insiders):
    """Every random number of round 2 from the round2 stream: one join coin per worker, then one standard normal per worker."""
    # rng: the round 2 stream, used by this part only
    rng = make_stream(seed, "round2")
    # join_coin: one uniform number in [0, 1) per worker, workers in person_id order; a worker joins when it falls below join_chance
    join_coin = rng.random(n_insiders)
    # z_worker: one standard normal per worker, in the same order, turned into the worker's value (the paper's Z^W_i)
    z_worker = rng.standard_normal(n_insiders)
    return {"join_coin": join_coin, "z_worker": z_worker}


def make_joins(join_coin, join_chance, firm_id):
    """Join dummy of each person: 1 for a worker whose coin falls below join_chance, 0 for everyone else (the paper's I_i)."""
    if not 0 <= join_chance <= 1:
        raise ValueError(f"join_chance must be between 0 and 1, not {join_chance}")
    # workers: True for each person who works in a firm of the pool, in person_id order, the order of join_coin
    workers = firm_id > 0
    if len(join_coin) != workers.sum():
        raise ValueError(f"{len(join_coin)} coins drawn for {workers.sum()} workers")
    # joins: 0 for everyone, then 1 for each worker whose coin falls below join_chance
    joins = np.zeros(len(firm_id), dtype=int)
    joins[workers] = (join_coin < join_chance).astype(int)
    return joins


def make_worker_values(z_worker, joins, firm_id, sigma_worker):
    """Each joiner's value of their own firm, a multiple of its first price, exp(sigma_w Z^W_i); 0 for the rest (the paper's theta_i)."""
    if sigma_worker < 0:
        raise ValueError(f"sigma_worker must be at least 0, not {sigma_worker}")
    # workers: True for each person who works in a firm of the pool, in person_id order, the order of z_worker
    workers = firm_id > 0
    if len(z_worker) != workers.sum():
        raise ValueError(f"{len(z_worker)} normals drawn for {workers.sum()} workers")
    # value: each worker's value; z 0 gives exactly the first price, so the median joiner values the firm at its first price
    value = np.zeros(len(firm_id))
    value[workers] = np.exp(sigma_worker * z_worker)
    # Only joiners keep their value
    return value * joins


def firm_totals(values, firm_id, n_firms):
    """Total of a per-person number over each firm's workers, in firm_id order."""
    # Add each person's number to their firm's total; bin 0 collects the outsiders and is dropped
    return np.bincount(firm_id, weights=values, minlength=n_firms + 1)[1:]


def make_floor_values(first_price, worker_block, floor_points):
    """Value of a usable point at each firm's floor price, at first prices, w p0_j / V^U_j; 0 with no workers (the paper's v_j)."""
    # A firm whose workers hold no usable points has nobody to bid, so a point there is worth 0
    return np.divide(worker_block * first_price, floor_points, out=np.zeros(len(first_price)), where=floor_points > 0)


def make_top_up_ratio(payout_share, cash_block, locked_share):
    """Points a buyer adds per usable point when spending all their cash, lambda_C a / (1 - a - phi) (the paper's mu)."""
    # usable_share: the share of every point left usable after round 1, 1 - a - phi, above 0 since the worker block is above 0
    usable_share = 1 - cash_block - locked_share
    if usable_share <= 0:
        raise ValueError(f"no usable points are left: 1 - cash_block - locked_share is {usable_share}")
    return payout_share * cash_block / usable_share


def make_planned_crowding(join_chance, top_up_ratio, exchange_open):
    """Crowding every worker plans for: join_chance of the floor points bid, every joiner buying, at least 1 (the paper's k hat)."""
    # A closed exchange sells no points, so bids can never pass the floor
    if not exchange_open:
        return 1.0
    return max(1.0, join_chance * (1 + top_up_ratio))


def make_points_bought(worker_value, floor_value_per_point, firm_id, cash, point_value, cash_value, planned_crowding, exchange_open):
    """Points bought in round 2: all cash over point_value for a joiner with theta_i v_j at least lambda k hat q*; else 0 (the paper's e_i)."""
    if cash_value <= 0:
        raise ValueError(f"cash_value must be above 0, not {cash_value}")
    # A closed exchange sells no points
    if not exchange_open:
        return np.zeros(len(cash))
    # own_floor_value: the floor value per point of each person's firm; firm ids start at 1, so index 0 gives outsiders 0
    own_floor_value = np.concatenate([[0.0], floor_value_per_point])[firm_id]
    # buys: True for a joiner whose value of a bought point at the planned crowding is at least the value of its cash; non-joiners have value 0
    buys = worker_value * own_floor_value >= cash_value * planned_crowding * point_value
    return np.where(buys, cash / point_value, 0.0)


def make_points_bid(joins, usable_points, points_bought):
    """Points each person bids in round 2: all usable points plus all points bought for a joiner, 0 for everyone else (the paper's b_i)."""
    return np.where(joins == 1, usable_points + points_bought, 0.0)


def clear_worker_auction(demand, floor_points, worker_block):
    """Each firm's round 2 price in points for the whole firm, its crowding and the share left unsold (the paper's pi^W_j and k_j)."""
    # ratio: all points bid over the floor; 0 for a firm with no workers, where nobody bids
    ratio = np.divide(demand, floor_points, out=np.zeros(len(demand)), where=floor_points > 0)
    # top: the points the block sells for, the floor or all points bid, whichever is larger
    top = np.maximum(floor_points, demand)
    # worker_price: points paid for the whole firm, top over w (the paper's pi^W_j); nan for a firm with no workers, where nothing is sold
    worker_price = np.divide(top, worker_block, out=np.full(len(top), np.nan), where=top > 0)
    # crowding: the price over the floor price, at least 1 (the paper's k_j)
    crowding = np.maximum(1.0, ratio)
    # unsold_round2: share of the firm the worker block leaves unsold, which goes to the fund; 0 once demand reaches the floor
    unsold_round2 = worker_block * (1 - np.minimum(1.0, ratio))
    return {"worker_price": worker_price, "crowding": crowding, "unsold_round2": unsold_round2}


def make_worker_shares(points_bid, worker_price, firm_id):
    """Share of their own firm each person gets in round 2, points bid over the worker price; 0 for everyone else (the paper's x_i)."""
    # bidders: True for each person who bid points, all of them workers of a firm with a price
    bidders = points_bid > 0
    # shares: 0 for everyone, then each bidder's points bid over their firm's price; firm j's price sits at index j - 1
    shares = np.zeros(len(points_bid))
    shares[bidders] = points_bid[bidders] / worker_price[firm_id[bidders] - 1]
    return shares


def make_ledger_round2(joins, usable_points, points_bought, cash):
    """Usable points and cash held after round 2: joiners bid every usable point, buyers spend all their cash, the rest is unchanged."""
    # points_after_round2: usable points still held, 0 for a joiner; locked points never move and stay out of the ledger
    points_after_round2 = np.where(joins == 1, 0.0, usable_points)
    # cash_after_round2: 0 for a buyer, whose cash the exchange holds until the settlement; unchanged for everyone else
    cash_after_round2 = np.where(points_bought > 0, 0.0, cash)
    return {"points_after_round2": points_after_round2, "cash_after_round2": cash_after_round2}


def add_to_fund(fund_share, unsold):
    """The fund's share of each firm after a round: what it held before plus the shares the round left unsold (the paper's F_j)."""
    return fund_share + unsold


def find_mistakes(points_bought, joins, cash, worker_value, floor_value_per_point, crowding, firm_id, point_value, cash_value, exchange_open):
    """Regret and missed dummies: buyers whose bought point was worth less than its cash at the final crowding, and joiners the reverse."""
    # own_floor_value: the floor value per point of each person's firm; index 0 is a placeholder for outsiders, who never buy
    own_floor_value = np.concatenate([[0.0], floor_value_per_point])[firm_id]
    # own_crowding: the crowding of each person's firm; index 0 is a placeholder for outsiders
    own_crowding = np.concatenate([[1.0], crowding])[firm_id]
    # pays: True for a joiner for whom a bought point was worth at least its cash at the final crowding, theta_i v_j >= lambda k_j q*
    pays = worker_value * own_floor_value >= cash_value * own_crowding * point_value
    # regret: a buyer for whom buying did not pay
    regret = (points_bought > 0) & ~pays
    # missed: a joiner with cash who did not buy although buying would have paid; nobody can miss with the exchange closed
    missed = exchange_open & (joins == 1) & (cash > 0) & (points_bought == 0) & pays
    return {"regret": regret.astype(int), "missed": missed.astype(int)}
