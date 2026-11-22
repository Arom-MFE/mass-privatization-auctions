"""Final holdings and the measures: what everyone ends with, valued at first prices with cash at face and at cash_value, and the measures of the objectives."""

import numpy as np
import pandas as pd


def check_top_group(top_group, n_people):
    """Stops the run unless the top group holds at least one person: top_group above 0 and at most 1, rounding to one person or more."""
    if not 0 < top_group <= 1:
        raise ValueError(f"top_group must be above 0 and at most 1, not {top_group}")
    if int(round(top_group * n_people)) < 1:
        raise ValueError(f"top_group {top_group} of {n_people} people rounds to nobody")


def make_fund_point_value(fund_share, first_price, total_fund_points):
    """Value of one fund point: the fund's share of every firm at first prices over all fund points, sum_j F_j p0_j / U (the paper's h)."""
    if total_fund_points < 0:
        raise ValueError(f"total_fund_points must be at least 0, not {total_fund_points}")
    # fund_value: the fund's share of every firm at its first price, added up over the firms (sum of F_j p0_j)
    fund_value = (fund_share * first_price).sum()
    # With nobody holding a fund point the fund must hold nothing, and a point of it is worth 0
    if total_fund_points == 0:
        if fund_value > 0:
            raise ValueError(f"the fund holds {fund_value:,.4f} of firm value at first prices but nobody holds a fund point")
        return 0.0
    return fund_value / total_fund_points


def make_wealth(cash, shares, first_price, firm_id, fund_points, fund_point_value, cash_value):
    """Each person's holdings at first prices: shares_value, fund_value, wealth_at_face and wealth_at_cash_value, one value per person (w_i and w^lambda_i)."""
    if not cash_value > 0:
        raise ValueError(f"cash_value must be above 0, not {cash_value}")
    # own_first_price: the first price of each person's firm; firm ids start at 1, so index 0 is a placeholder for outsiders, who hold no shares
    own_first_price = np.concatenate([[0.0], first_price])[firm_id]
    # shares_value: each person's shares of their own firm at its first price (x_i p0_j(i))
    shares_value = shares * own_first_price
    # fund_value: each person's fund points at the value of a fund point (u_i h)
    fund_value = fund_points * fund_point_value
    # wealth_at_face: cash at face plus shares and fund points at first prices (w_i)
    wealth_at_face = cash + shares_value + fund_value
    # wealth_at_cash_value: the same with cash at cash_value, the units of round 2's buy rule (w^lambda_i)
    wealth_at_cash_value = cash_value * cash + shares_value + fund_value
    return {"shares_value": shares_value, "fund_value": fund_value, "wealth_at_face": wealth_at_face,
            "wealth_at_cash_value": wealth_at_cash_value}


def make_groups(firm_id, joins, points_bought):
    """True/False arrays of the measure groups, one value per person: everyone, passive, outsiders, workers_not_joining, joiners, joiners_not_buying and buyers."""
    # outsiders: people who work in no firm of the pool
    outsiders = firm_id == 0
    # workers_not_joining: workers who did not take part in round 2, treated exactly like outsiders
    workers_not_joining = (firm_id > 0) & (joins == 0)
    # everyone: True for every person
    everyone = np.ones(len(firm_id), dtype=bool)
    # passive: everyone who did nothing in round 2, the outsiders and the workers who did not join
    passive = outsiders | workers_not_joining
    # joiners: workers who took part in round 2
    joiners = joins == 1
    # joiners_not_buying: joiners who bought no points
    joiners_not_buying = joiners & (points_bought == 0)
    # buyers: joiners who bought points on the exchange, exactly the people the settlement treats as buyers
    buyers = points_bought > 0
    return {"everyone": everyone, "passive": passive, "outsiders": outsiders, "workers_not_joining": workers_not_joining,
            "joiners": joiners, "joiners_not_buying": joiners_not_buying, "buyers": buyers}


def make_value_per_point(wealth, points, point_value):
    """Each person's wealth over the full value of their points at first prices, wealth / (point_value * points) (r_i)."""
    if not point_value > 0:
        raise ValueError(f"point_value must be above 0, not {point_value}")
    if np.any(points <= 0):
        raise ValueError(f"every person's points must be above 0, not {np.min(points)}")
    return wealth / (point_value * points)


def make_group_table(groups, points, cash, shares_value, fund_value, wealth_at_face, wealth_at_cash_value, point_value):
    """Group table: each group's people, points, holdings per point and value per point both ways, one row per group (r bar_G)."""
    # value_per_point_at_face: each person's value per point with cash at face (r_i)
    value_per_point_at_face = make_value_per_point(wealth_at_face, points, point_value)
    # value_per_point_at_cash_value: each person's value per point with cash at cash_value
    value_per_point_at_cash_value = make_value_per_point(wealth_at_cash_value, points, point_value)
    # rows: one row per group, in the dict's order
    rows = []
    for in_group in groups.values():
        # A group with nobody in it has no measures: people 0, points 0 and nan elsewhere
        if in_group.sum() == 0:
            rows.append({"people": 0, "points": 0.0, "cash_per_point": np.nan, "shares_per_point": np.nan,
                         "fund_per_point": np.nan, "value_per_point_at_face": np.nan,
                         "value_per_point_at_cash_value": np.nan, "value_spread_at_face": np.nan,
                         "value_spread_at_cash_value": np.nan})
            continue
        # full_value: the group's points at point_value, their full value at first prices
        full_value = point_value * points[in_group].sum()
        # Each holding and each wealth of the group over its full value; the spreads compare its richest and poorest per point
        rows.append({"people": int(in_group.sum()), "points": points[in_group].sum(),
                     "cash_per_point": cash[in_group].sum() / full_value,
                     "shares_per_point": shares_value[in_group].sum() / full_value,
                     "fund_per_point": fund_value[in_group].sum() / full_value,
                     "value_per_point_at_face": wealth_at_face[in_group].sum() / full_value,
                     "value_per_point_at_cash_value": wealth_at_cash_value[in_group].sum() / full_value,
                     "value_spread_at_face": divide_or_nan(value_per_point_at_face[in_group].max(),
                                                           value_per_point_at_face[in_group].min()),
                     "value_spread_at_cash_value": divide_or_nan(value_per_point_at_cash_value[in_group].max(),
                                                                 value_per_point_at_cash_value[in_group].min())})
    return pd.DataFrame(rows, index=pd.Index(list(groups), name="group"))


def make_transfer(wealth, points, in_group):
    """What a group holds above the same value per point as everyone, its wealth less its share of points times all wealth; 0 for a group with nobody in it (Pi)."""
    # points_share: the group's share of all points issued
    points_share = points[in_group].sum() / points.sum()
    return wealth[in_group].sum() - points_share * wealth.sum()


def divide_or_nan(numerator, denominator):
    """numerator / denominator for two numbers; nan when either is nan or the denominator is 0, for a measure that does not exist."""
    # A measure of nothing does not exist: nan by rule, never a warning
    if np.isnan(numerator) or np.isnan(denominator) or denominator == 0:
        return np.nan
    return numerator / denominator


def make_gini(values):
    """Gini coefficient of the values: the average gap between two people over twice the average; 0 when all are equal, 1 when one holds everything (G)."""
    # No values, no measure
    if len(values) == 0:
        return np.nan
    if np.any(values < 0):
        raise ValueError(f"every value must be at least 0, not {np.min(values)}")
    # n: number of values
    n = len(values)
    # total: all values together
    total = values.sum()
    # Nobody holds anything, so nobody holds more than anyone else
    if total == 0:
        return 0.0
    # sorted_values: the values from the smallest up
    sorted_values = np.sort(values)
    # rank: each sorted value's rank, 1 for the smallest
    rank = np.arange(1, n + 1)
    # This equals the double sum over all pairs, sum_i sum_k |v_i - v_k| / (2 n^2 mean), in one pass
    return 2 * (rank * sorted_values).sum() / (n * total) - (n + 1) / n


def make_top_group(values, top_group):
    """True for the people in the top group, the top_group share of people with the largest values; ties at the edge go to the later person in people order."""
    check_top_group(top_group, len(values))
    # n_top: people in the top group, the share rounded to whole people
    n_top = int(round(top_group * len(values)))
    # order: positions of the values from the smallest up; the stable sort keeps equal values in people order
    order = np.argsort(values, kind="stable")
    # in_top: False for everyone, then True for the n_top largest values
    in_top = np.zeros(len(values), dtype=bool)
    in_top[order[-n_top:]] = True
    return in_top


def make_top_share(values, top_group):
    """Share of all values the top group holds (the paper's T_1% at top_group 0.01)."""
    return divide_or_nan(values[make_top_group(values, top_group)].sum(), values.sum())


def make_lorenz_curve(values):
    """Lorenz curve: people_share and value_share, n + 1 points each from 0 to 1, the share of people from the poorest up against the share of the total they hold."""
    # total: all values together
    total = values.sum()
    if not total > 0:
        raise ValueError(f"the values must add up to more than 0, not {total}")
    # n: number of values
    n = len(values)
    # sorted_values: the values from the smallest up
    sorted_values = np.sort(values)
    # people_share: the share of people counted from the poorest, 0 to 1 in n steps
    people_share = np.arange(n + 1) / n
    # value_share: the share of the total those people hold, 0 to 1
    value_share = np.concatenate([[0.0], np.cumsum(sorted_values)]) / total
    return {"people_share": people_share, "value_share": value_share}


def check_owners(cash_block, worker_shares_held, fund_share):
    """Stops the run unless every firm is owned exactly once: the cash block, the workers' shares and the fund add up to 1 (a + X_j + F_j = 1)."""
    # total: each firm's owners' shares added up, in firm_id order
    total = cash_block + worker_shares_held + fund_share
    if not np.allclose(total, 1):
        # worst: the position of the firm furthest from being owned once; firm j sits at position j - 1
        worst = np.argmax(np.abs(total - 1))
        raise ValueError(f"firm {worst + 1} is not owned exactly once: cash_block, the workers' shares and the fund share "
                         f"add up to {total[worst]}, not 1")


def make_firm_results(first_price, book_value, reserve, cash_paid, top_value, unsold, demand, worker_price, point_value, worker_block):
    """The firm measures by name: prices over book value, the state's share, the winners' surplus and the worker blocks' prices (rho_K)."""
    # priced_firms_share: the share of firms whose cash block sold for more than 0
    priced_firms_share = (cash_paid > 0).sum() / len(cash_paid)
    # booked: True for each firm with a book value above 0; a firm with no workers has book value 0
    booked = book_value > 0
    # min_price_over_book and max_price_over_book: first price over book value across the firms with a book value; nan when none has one
    if booked.sum() == 0:
        min_price_over_book = np.nan
        max_price_over_book = np.nan
    else:
        # price_over_book_by_firm: each such firm's first price over its book value
        price_over_book_by_firm = first_price[booked] / book_value[booked]
        min_price_over_book = price_over_book_by_firm.min()
        max_price_over_book = price_over_book_by_firm.max()
    # price_over_book: all cash paid over all reserves, the pool's first price over its book value (rho_K)
    price_over_book = cash_paid.sum() / reserve.sum()
    # state_share_of_top_value: the share of the winners' values the state receives as cash
    state_share_of_top_value = cash_paid.sum() / top_value.sum()
    # total_winners_surplus: what the winners keep, their values less the cash they paid, over all firms
    total_winners_surplus = (top_value - cash_paid).sum()
    # worker_blocks_sold_share: the share of all worker blocks round 2 sold
    worker_blocks_sold_share = 1 - unsold.sum() / (len(unsold) * worker_block)
    # priced: True for each firm with a worker price; a firm whose workers hold no usable points has none
    priced = ~np.isnan(worker_price)
    # median, min and max worker price share: the round 2 price in cash over the first price across the priced firms; nan when none is priced
    if priced.sum() == 0:
        median_worker_price_share = np.nan
        min_worker_price_share = np.nan
        max_worker_price_share = np.nan
    else:
        # share: each priced firm's round 2 price in cash over its first price (q* pi^W_j / p0_j)
        share = point_value * worker_price[priced] / first_price[priced]
        median_worker_price_share = np.median(share)
        min_worker_price_share = share.min()
        max_worker_price_share = share.max()
    # worker_price_share: all points bid in cash over the worker shares sold at first prices; nan when nothing is sold
    worker_price_share = divide_or_nan(point_value * demand.sum(), ((worker_block - unsold) * first_price).sum())
    return {"priced_firms_share": priced_firms_share, "min_price_over_book": min_price_over_book,
            "max_price_over_book": max_price_over_book, "price_over_book": price_over_book,
            "state_share_of_top_value": state_share_of_top_value, "total_winners_surplus": total_winners_surplus,
            "worker_blocks_sold_share": worker_blocks_sold_share, "median_worker_price_share": median_worker_price_share,
            "min_worker_price_share": min_worker_price_share, "max_worker_price_share": max_worker_price_share,
            "worker_price_share": worker_price_share}


def make_wealth_results(groups, group_table, wealth_at_face, wealth_at_cash_value, points, cash, fund_point_value, point_value,
                        cash_value, top_group):
    """The wealth measures by name, at face and at cash value: values per point by group, the joiners' premium and transfer, Ginis and top shares (Pi, G, T_1%)."""
    # passive: True for the outsiders and the workers who did not join
    passive = groups["passive"]
    # transfer_at_face: what the joiners hold above everyone's value per point, cash at face (Pi)
    transfer_at_face = make_transfer(wealth_at_face, points, groups["joiners"])
    # transfer_at_cash_value: the same with cash at cash_value
    transfer_at_cash_value = make_transfer(wealth_at_cash_value, points, groups["joiners"])
    # top_at_face: True for the people in the top group by wealth at face
    top_at_face = make_top_group(wealth_at_face, top_group)
    # top_at_cash_value: True for the people in the top group by wealth at cash value
    top_at_cash_value = make_top_group(wealth_at_cash_value, top_group)
    return {
        # the value of a fund point, then the value per point of everyone and of each group, the passive spread and the joiners' premium
        "fund_point_value": fund_point_value,
        "avg_value_per_point_at_face": group_table.loc["everyone", "value_per_point_at_face"],
        "avg_value_per_point_at_cash_value": group_table.loc["everyone", "value_per_point_at_cash_value"],
        "passive_value_per_point_at_face": group_table.loc["passive", "value_per_point_at_face"],
        "passive_value_per_point_at_cash_value": group_table.loc["passive", "value_per_point_at_cash_value"],
        "joiners_value_per_point_at_face": group_table.loc["joiners", "value_per_point_at_face"],
        "joiners_value_per_point_at_cash_value": group_table.loc["joiners", "value_per_point_at_cash_value"],
        "joiners_not_buying_value_per_point_at_face": group_table.loc["joiners_not_buying", "value_per_point_at_face"],
        "joiners_not_buying_value_per_point_at_cash_value": group_table.loc["joiners_not_buying",
                                                                            "value_per_point_at_cash_value"],
        "buyers_value_per_point_at_face": group_table.loc["buyers", "value_per_point_at_face"],
        "buyers_value_per_point_at_cash_value": group_table.loc["buyers", "value_per_point_at_cash_value"],
        "passive_value_spread_at_face": group_table.loc["passive", "value_spread_at_face"],
        "passive_value_spread_at_cash_value": group_table.loc["passive", "value_spread_at_cash_value"],
        "joiners_premium_at_face": divide_or_nan(group_table.loc["joiners", "value_per_point_at_face"],
                                                 group_table.loc["passive", "value_per_point_at_face"]),
        "joiners_premium_at_cash_value": divide_or_nan(group_table.loc["joiners", "value_per_point_at_cash_value"],
                                                       group_table.loc["passive", "value_per_point_at_cash_value"]),
        # the transfer to the joiners and its share of the passive people's wealth
        "transfer_to_joiners_at_face": transfer_at_face,
        "transfer_to_joiners_at_cash_value": transfer_at_cash_value,
        "transfer_share_of_passive_at_face": divide_or_nan(transfer_at_face, wealth_at_face[passive].sum()),
        "transfer_share_of_passive_at_cash_value": divide_or_nan(transfer_at_cash_value, wealth_at_cash_value[passive].sum()),
        # cash per person, and what a fund point sells for against what it is worth held
        "avg_cash_per_person": cash.sum() / len(cash),
        "sell_over_hold_at_face": divide_or_nan(point_value, fund_point_value),
        "sell_over_hold_at_cash_value": divide_or_nan(cash_value * point_value, fund_point_value),
        # the Ginis of points and wealth, for everyone and for the passive people
        "gini_points": make_gini(points),
        "gini_wealth_at_face": make_gini(wealth_at_face),
        "gini_wealth_at_cash_value": make_gini(wealth_at_cash_value),
        "gini_points_passive": make_gini(points[passive]),
        "gini_wealth_passive_at_face": make_gini(wealth_at_face[passive]),
        "gini_wealth_passive_at_cash_value": make_gini(wealth_at_cash_value[passive]),
        # the top group's share of points and of wealth, and the share of joiners in it
        "top_share_points": make_top_share(points, top_group),
        "top_share_wealth_at_face": make_top_share(wealth_at_face, top_group),
        "top_share_wealth_at_cash_value": make_top_share(wealth_at_cash_value, top_group),
        "joiners_share_of_top_at_face": groups["joiners"][top_at_face].mean(),
        "joiners_share_of_top_at_cash_value": groups["joiners"][top_at_cash_value].mean(),
    }
