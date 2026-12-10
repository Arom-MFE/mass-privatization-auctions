"""Russia's 1992 to 1994 voucher program run on a world: the closed subscription, the voucher market and the voucher auctions."""

import numpy as np

from sim.worker_auction import firm_totals
from sim.outcomes import make_wealth


def draw_voucher_program(seed, n_people):
    """Every random number of the voucher program from the fifth child of the seed: one use coin per person, then one firm coin per person."""
    # rng: the voucher program's stream, the fifth child of the seed; sim's four streams are the first four and do not move
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(5)[4])
    # use_coin: one uniform number in [0, 1) per person, in person_id order, deciding what an outsider does with their points
    use_coin = rng.random(n_people)
    # firm_coin: one uniform number in [0, 1) per person, in the same order, picking a bidding outsider's home firm
    firm_coin = rng.random(n_people)
    return {"use_coin": use_coin, "firm_coin": firm_coin}


def check_program_split(insider_block, auction_block, state_block):
    """Stops the run unless the three blocks of every firm add up to one, each between 0 and 1 and the auction block above 0 (w_R + c_R + s_R = 1)."""
    # blocks: the three shares of every firm, in the order insiders, auction, state
    blocks = np.array([insider_block, auction_block, state_block])
    if np.any(blocks < 0) or np.any(blocks > 1):
        raise ValueError(f"each block must be between 0 and 1, not insiders {insider_block}, auction {auction_block}, "
                         f"state {state_block}")
    if auction_block <= 0:
        raise ValueError(f"auction_block must be above 0, since every firm has a voucher auction, not {auction_block}")
    if not np.isclose(blocks.sum(), 1):
        raise ValueError(f"the three blocks must add up to one, not {blocks.sum()}")


def check_program_shares(price_over_book, sold_share, fund_share, insider_buy_share):
    """Stops the run unless the official price is at least 0, the shares of points sold and placed in the fund are at least 0 and beta is between 0 and 1."""
    if price_over_book < 0:
        raise ValueError(f"price_over_book must be at least 0, not {price_over_book}")
    if sold_share < 0 or fund_share < 0:
        raise ValueError(f"sold_share and fund_share must be at least 0, not {sold_share} and {fund_share}")
    if not 0 <= insider_buy_share <= 1:
        raise ValueError(f"insider_buy_share must be between 0 and 1, not {insider_buy_share}")


def check_weights(weights, name):
    """Stops the run unless the firms' weights are all at least 0 and add up to more than 0."""
    if np.any(weights < 0):
        raise ValueError(f"the firms' {name} must be at least 0, not {np.min(weights)}")
    if not weights.sum() > 0:
        raise ValueError(f"the firms' {name} must add up to more than 0, not {weights.sum()}")


def make_face_value(total_book_value, total_points):
    """Face value of a point: the book value of all firms over all points (F)."""
    return total_book_value / total_points


def make_official_prices(book_value, insider_block, price_over_book):
    """Official price of each firm's insider block at the closed subscription, price_over_book * insider_block * book_value (gamma w_R K_j)."""
    return price_over_book * insider_block * book_value


def make_tender_shares(official_price, face_value, worker_points):
    """Share of their points each firm's workers hand in at face value toward the official price, at most 1; 0 for a firm with no workers (tau_j)."""
    # needed_points: the points at face value that pay the whole official price
    needed_points = official_price / face_value
    # ratio: the needed points over the workers' points; 0 for a firm with no workers, which has no closed subscription
    ratio = np.divide(needed_points, worker_points, out=np.zeros(len(worker_points)), where=worker_points > 0)
    return np.minimum(1.0, ratio)


def make_points_tendered(points, firm_id, tender_share):
    """Points each person hands in at the closed subscription: their firm's tender share of their points; 0 for outsiders (tau_j B_i)."""
    # own_tender_share: the tender share of each person's firm; firm ids start at 1, so index 0 gives outsiders 0
    own_tender_share = np.concatenate([[0.0], tender_share])[firm_id]
    return own_tender_share * points


def make_cash_parts(official_price, face_value, firm_points_tendered):
    """The part of each official price left for cash once the tendered points are counted at face value, never below 0 (C_j)."""
    return np.maximum(0.0, official_price - face_value * firm_points_tendered)


def make_subscription_shares(points, firm_id, worker_points, insider_block):
    """Share of their own firm each worker gets at the closed subscription, insider_block by points (w_R B_i / V^W_j); 0 for outsiders."""
    # own_worker_points: the points of each person's firm's workers; index 0 is a placeholder 1 for outsiders, who get nothing
    own_worker_points = np.concatenate([[1.0], worker_points])[firm_id]
    return np.where(firm_id > 0, insider_block * points / own_worker_points, 0.0)


def make_use_chances(points, firm_id, sold_share, fund_share):
    """The outsiders' share of all points and the chances that an outsider sells their points or places them in the fund (o, zeta_S / o, zeta_F / o)."""
    # outsider_share: the outsiders' share of all points (o)
    outsider_share = points[firm_id == 0].sum() / points.sum()
    if sold_share + fund_share > outsider_share and not np.isclose(sold_share + fund_share, outsider_share):
        raise ValueError(f"sold_share {sold_share} plus fund_share {fund_share} is more than the outsiders' share of all "
                         f"points, {outsider_share:.4f}")
    # With no outsiders nobody sells or places points in the fund
    if outsider_share == 0:
        return {"outsider_share": 0.0, "sell_chance": 0.0, "fund_chance": 0.0}
    # sell_chance: the chance that an outsider sells their points for cash (zeta_S / o)
    sell_chance = sold_share / outsider_share
    # fund_chance: the chance that an outsider places their points in the fund (zeta_F / o)
    fund_chance = fund_share / outsider_share
    return {"outsider_share": outsider_share, "sell_chance": sell_chance, "fund_chance": fund_chance}


def make_voucher_uses(use_coin, firm_id, sell_chance, fund_chance):
    """True/False per person: sells, in_fund and bids, what each outsider does with their points; all False for workers."""
    # outsider: True for each person who works in no firm of the pool
    outsider = firm_id == 0
    # sells: outsiders whose coin falls below the sell chance
    sells = outsider & (use_coin < sell_chance)
    # in_fund: outsiders whose coin falls in the next fund_chance
    in_fund = outsider & (use_coin >= sell_chance) & (use_coin < sell_chance + fund_chance)
    # bids: the other outsiders, who bid their points in their home firm's auction
    bids = outsider & (use_coin >= sell_chance + fund_chance)
    return {"sells": sells, "in_fund": in_fund, "bids": bids}


def make_use_labels(firm_id, sells, in_fund):
    """The word for what each person does with their points: worker, sells, fund or bids."""
    return np.where(firm_id > 0, "worker", np.where(sells, "sells", np.where(in_fund, "fund", "bids")))


def make_home_firms(firm_coin, home_weights):
    """Each person's home firm, picked by their firm coin with chances proportional to the home weights, firm ids from 1 (H_i)."""
    # home_share: each firm's chance to be picked
    home_share = home_weights / home_weights.sum()
    # The cap keeps a coin just under 1 inside the last firm
    return np.minimum(np.searchsorted(np.cumsum(home_share), firm_coin, side="right") + 1, len(home_weights))


def make_bid_firms(firm_id, bids, home_firm):
    """The firm each person bids in: a worker's own firm, a bidding outsider's home firm, 0 for everyone else."""
    return np.where(firm_id > 0, firm_id, np.where(bids, home_firm, 0))


def make_points_bid(points, points_tendered, firm_id, bids):
    """Points each person bids in a voucher auction: a worker's points left after the subscription, a bidding outsider's points, 0 for everyone else (b_i)."""
    return np.where(firm_id > 0, points - points_tendered, np.where(bids, points, 0.0))


def make_pooled_demand(pooled_points, pooled_weights):
    """Pooled points spread over the firms in proportion to the pooled weights."""
    return pooled_points * (pooled_weights / pooled_weights.sum())


def clear_voucher_auction(demand, first_price, auction_block):
    """Each firm's voucher auction: what a point bid buys at first prices, the price in points for the whole firm and the share unsold (v_j)."""
    # sold: True for each firm where anyone bids
    sold = demand > 0
    # value_per_point: the auction block at the first price over all points bid; 0 where nobody bids (v_j)
    value_per_point = np.divide(auction_block * first_price, demand, out=np.zeros(len(demand)), where=sold)
    # point_price: the points bid for the whole firm
    point_price = demand / auction_block
    # unsold: the auction block where nobody bids, which stays with the state
    unsold = np.where(sold, 0.0, auction_block)
    return {"value_per_point": value_per_point, "point_price": point_price, "unsold": unsold}


def make_pooled_point_value(value_per_point, pooled_weights):
    """Value of a fund point: what a point buys in each firm, weighted by the firm's share of the pooled weights (h_R)."""
    return ((pooled_weights / pooled_weights.sum()) * value_per_point).sum()


def make_voucher_price(pooled_point_value, cash_value):
    """Price of a point in cash: the fund point value over max(1, cash_value), which leaves a seller as well off as holding the point (q_R)."""
    if not cash_value > 0:
        raise ValueError(f"cash_value must be above 0, not {cash_value}")
    return pooled_point_value / max(1.0, cash_value)


def make_insider_bought(bought_demand, worker_points, insider_buy_share):
    """Sold points bid in each firm that its own workers bought with company money, insider_buy_share of them; 0 for a firm with no workers."""
    return np.where(worker_points > 0, insider_buy_share * bought_demand, 0.0)


def make_auction_shares(points_bid, bid_firm, demand, auction_block):
    """Share of a firm each person wins in its voucher auction, the auction block by points bid; 0 for everyone who bid nothing."""
    # own_demand: all points bid in each person's bid firm; index 0 is a placeholder 1 for people who bid nowhere
    own_demand = np.concatenate([[1.0], demand])[bid_firm]
    # Only people who bid divide, so a firm nobody bids in divides nothing
    return np.divide(auction_block * points_bid, own_demand, out=np.zeros(len(points_bid)), where=points_bid > 0)


def make_bought_shares(points, firm_id, worker_points, firm_bought_shares):
    """Each worker's part of the shares their firm's company money won, split among the firm's workers by points; 0 for outsiders."""
    # own_bought_shares: the shares company money won in each person's firm; index 0 is a placeholder 0 for outsiders
    own_bought_shares = np.concatenate([[0.0], firm_bought_shares])[firm_id]
    # own_worker_points: the points of each person's firm's workers; index 0 is a placeholder 1 for outsiders
    own_worker_points = np.concatenate([[1.0], worker_points])[firm_id]
    return own_bought_shares * points / own_worker_points


def make_stakes(demand, workers_bids, citizens_bids, fund_demand, investor_demand, firm_bought_shares, worker_points, unsold,
                insider_block, auction_block, state_block):
    """Each firm's owners: investors, workers, citizens, funds and state, five per-firm shares that add up to one in every firm."""
    # sold: True for each firm where anyone bids
    sold = demand > 0
    # subscription_stake: the insider block of each firm with workers; a firm with no workers keeps it with the state
    subscription_stake = np.where(worker_points > 0, insider_block, 0.0)
    # investors: the auction block won by the sold points outside investors bought
    investors = np.divide(auction_block * investor_demand, demand, out=np.zeros(len(demand)), where=sold)
    # workers_auction: the auction block won by the workers' own points
    workers_auction = np.divide(auction_block * workers_bids, demand, out=np.zeros(len(demand)), where=sold)
    # workers: the insider block, the workers' own auction shares and what company money won
    workers = subscription_stake + workers_auction + firm_bought_shares
    # citizens: the auction block won by the bidding outsiders' points
    citizens = np.divide(auction_block * citizens_bids, demand, out=np.zeros(len(demand)), where=sold)
    # funds: the auction block won by the fund's points
    funds = np.divide(auction_block * fund_demand, demand, out=np.zeros(len(demand)), where=sold)
    # state: the state block, the unsold auction block and the insider block of a firm with no workers
    state = state_block + unsold + (insider_block - subscription_stake)
    return {"investors": investors, "workers": workers, "citizens": citizens, "funds": funds, "state": state}


def run_voucher_program(points, firm_id, book_value, first_price, use_coin, firm_coin, insider_block, auction_block,
                        state_block, price_over_book, sold_share, fund_share, insider_buy_share, home_weights,
                        pooled_weights, cash_value):
    """The voucher program run once on a world: the subscription, the uses of points, the auctions, what everyone ends with and who owns each firm, by name."""
    check_program_split(insider_block, auction_block, state_block)
    check_program_shares(price_over_book, sold_share, fund_share, insider_buy_share)
    check_weights(home_weights, "home weights")
    check_weights(pooled_weights, "pooled weights")
    # n_firms: firms in the pool
    n_firms = len(book_value)
    # worker_points: the points of each firm's workers together (V^W_j)
    worker_points = firm_totals(points, firm_id, n_firms)
    # face_value: the face value of a point (F)
    face_value = make_face_value(book_value.sum(), points.sum())
    # official_price: the official price of each firm's insider block (gamma w_R K_j)
    official_price = make_official_prices(book_value, insider_block, price_over_book)
    # tender_share: the share of their points each firm's workers hand in (tau_j)
    tender_share = make_tender_shares(official_price, face_value, worker_points)
    # points_tendered: the points each person hands in at the subscription
    points_tendered = make_points_tendered(points, firm_id, tender_share)
    # cash_part: the part of each official price due in cash, which inflation wiped out (C_j)
    cash_part = make_cash_parts(official_price, face_value, firm_totals(points_tendered, firm_id, n_firms))
    # subscription_shares: each worker's share of the insider block
    subscription_shares = make_subscription_shares(points, firm_id, worker_points, insider_block)
    # chances: the outsiders' share of points and the chances to sell or to place points in the fund
    chances = make_use_chances(points, firm_id, sold_share, fund_share)
    # uses: what each outsider does with their points
    uses = make_voucher_uses(use_coin, firm_id, chances["sell_chance"], chances["fund_chance"])
    # home_firm: each person's home firm (H_i)
    home_firm = make_home_firms(firm_coin, home_weights)
    # bid_firm: the firm each person bids in, 0 for nowhere
    bid_firm = make_bid_firms(firm_id, uses["bids"], home_firm)
    # points_bid: the points each person bids directly (b_i)
    points_bid = make_points_bid(points, points_tendered, firm_id, uses["bids"])
    # direct_demand: the points bid directly in each firm
    direct_demand = firm_totals(points_bid, bid_firm, n_firms)
    # fund_points_total: all points placed in the fund
    fund_points_total = points[uses["in_fund"]].sum()
    # sold_points_total: all points sold for cash
    sold_points_total = points[uses["sells"]].sum()
    # fund_demand: the fund's points bid in each firm
    fund_demand = make_pooled_demand(fund_points_total, pooled_weights)
    # bought_demand: the sold points bid in each firm by whoever bought them
    bought_demand = make_pooled_demand(sold_points_total, pooled_weights)
    # demand: all points bid in each firm (D_j)
    demand = direct_demand + fund_demand + bought_demand
    # clearing: what a point buys in each firm, its price in points and the share unsold
    clearing = clear_voucher_auction(demand, first_price, auction_block)
    # pooled_point_value: the value of a fund point (h_R)
    pooled_point_value = make_pooled_point_value(clearing["value_per_point"], pooled_weights)
    # voucher_price: the cash a point sells for (q_R)
    voucher_price = make_voucher_price(pooled_point_value, cash_value)
    # insider_bought: the sold points bid in each firm that its own workers bought with company money
    insider_bought = make_insider_bought(bought_demand, worker_points, insider_buy_share)
    # firm_bought_shares: the share of each firm those points win; 0 where nobody bids
    firm_bought_shares = np.divide(auction_block * insider_bought, demand, out=np.zeros(n_firms), where=demand > 0)
    # auction_shares: the share each person wins with their own points
    auction_shares = make_auction_shares(points_bid, bid_firm, demand, auction_block)
    # bought_shares: each worker's part of the shares company money won
    bought_shares = make_bought_shares(points, firm_id, worker_points, firm_bought_shares)
    # shares: each person's share of the firm they bid in
    shares = subscription_shares + auction_shares + bought_shares
    # fund_points: the points each person holds in the fund
    fund_points = np.where(uses["in_fund"], points, 0.0)
    # cash: the cash each seller gets for their points
    cash = np.where(uses["sells"], points * voucher_price, 0.0)
    # wealth: each person's holdings at first prices; bid_firm is the firm index, since everyone's shares are in the firm they bid in
    wealth = make_wealth(cash, shares, first_price, bid_firm, fund_points, pooled_point_value, cash_value)
    # workers_bids: the points each firm's workers bid in its auction
    workers_bids = firm_totals(np.where(firm_id > 0, points_bid, 0.0), firm_id, n_firms)
    # stakes: each firm's five owners
    stakes = make_stakes(demand, workers_bids, direct_demand - workers_bids, fund_demand, bought_demand - insider_bought,
                         firm_bought_shares, worker_points, clearing["unsold"], insider_block, auction_block, state_block)
    # workers_points_paid: all points the workers paid, at the subscription and in the auctions
    workers_points_paid = points_tendered.sum() + workers_bids.sum()
    # own_first_price: the first price of each person's firm; index 0 is a placeholder 0 for outsiders
    own_first_price = np.concatenate([[0.0], first_price])[firm_id]
    # workers_shares_value: the shares workers got for their own points at first prices, without the bought shares
    workers_shares_value = ((subscription_shares + np.where(firm_id > 0, auction_shares, 0.0)) * own_first_price).sum()
    # block_value: the insider blocks of the firms with workers at first prices
    block_value = (np.where(worker_points > 0, insider_block, 0.0) * first_price).sum()
    return {"worker_points": worker_points, "face_value": face_value, "official_price": official_price,
            "tender_share": tender_share, "points_tendered": points_tendered, "cash_part": cash_part,
            "outsider_share": chances["outsider_share"], "sells": uses["sells"], "in_fund": uses["in_fund"],
            "bids": uses["bids"], "voucher_use": make_use_labels(firm_id, uses["sells"], uses["in_fund"]),
            "bid_firm": bid_firm, "points_bid": points_bid, "direct_demand": direct_demand, "fund_demand": fund_demand,
            "bought_demand": bought_demand, "insider_bought": insider_bought, "demand": demand,
            "value_per_point": clearing["value_per_point"], "point_price": clearing["point_price"],
            "unsold": clearing["unsold"], "pooled_point_value": pooled_point_value, "voucher_price": voucher_price,
            "shares": shares, "fund_points": fund_points, "cash": cash, "shares_value": wealth["shares_value"],
            "fund_value": wealth["fund_value"], "wealth_at_face": wealth["wealth_at_face"],
            "wealth_at_cash_value": wealth["wealth_at_cash_value"], "stakes": stakes,
            "fund_points_total": fund_points_total, "sold_points_total": sold_points_total,
            "workers_points_paid": workers_points_paid, "workers_shares_value": workers_shares_value,
            "block_value": block_value}
