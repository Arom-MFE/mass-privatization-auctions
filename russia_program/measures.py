"""The comparison measures, the same for our design and for the Russian program: the groups, what each ends with, and who owns the firms."""

from sim.outcomes import (make_groups, make_value_per_point, make_transfer, divide_or_nan, make_gini, make_top_group,
                          make_top_share)


def make_comparison_groups(firm_id):
    """True/False arrays of the groups both systems share, one value per person: everyone, workers and outsiders."""
    # everyone: True for every person, since no firm_id is below 0
    everyone = firm_id >= 0
    # workers: people who work in a firm of the pool
    workers = firm_id > 0
    # outsiders: people who work in no firm of the pool
    outsiders = firm_id == 0
    return {"everyone": everyone, "workers": workers, "outsiders": outsiders}


def make_design_groups(firm_id, joins, points_bought):
    """The shared groups, then our design's own: passive, workers_not_joining, joiners, joiners_not_buying and buyers, from sim's make_groups."""
    # shared: everyone, workers and outsiders
    shared = make_comparison_groups(firm_id)
    # design: sim's groups of our design
    design = make_groups(firm_id, joins, points_bought)
    return {**shared, "passive": design["passive"], "workers_not_joining": design["workers_not_joining"],
            "joiners": design["joiners"], "joiners_not_buying": design["joiners_not_buying"], "buyers": design["buyers"]}


def make_program_groups(firm_id, sells, in_fund, bids):
    """The shared groups, then the Russian program's own: sellers, fund_holders and direct_bidders."""
    # shared: everyone, workers and outsiders
    shared = make_comparison_groups(firm_id)
    return {**shared, "sellers": sells, "fund_holders": in_fund, "direct_bidders": bids}


def make_comparison(group_table, wealth_at_face, wealth_at_cash_value, points, firm_id, point_value, top_group):
    """The 24 wealth measures by name, at face and at cash value: values per point, the workers' premium and transfer, Ginis and top shares (Pi, G, T_1%)."""
    # workers: True for each person who works in a firm of the pool
    workers = firm_id > 0
    # outsiders: True for each person who works in no firm of the pool
    outsiders = firm_id == 0
    # value_per_point_at_face: each person's wealth at face over the full value of their points (r_i)
    value_per_point_at_face = make_value_per_point(wealth_at_face, points, point_value)
    # value_per_point_at_cash_value: the same with cash at cash_value
    value_per_point_at_cash_value = make_value_per_point(wealth_at_cash_value, points, point_value)
    # The lowest and highest outsider values per point do not exist without outsiders
    if outsiders.sum() == 0:
        # lowest_at_face: the poorest outsider's value per point at face, nan by rule
        lowest_at_face = float("nan")
        # highest_at_face: the richest outsider's value per point at face, nan by rule
        highest_at_face = float("nan")
        # lowest_at_cash_value: the poorest outsider's value per point at cash value, nan by rule
        lowest_at_cash_value = float("nan")
        # highest_at_cash_value: the richest outsider's value per point at cash value, nan by rule
        highest_at_cash_value = float("nan")
    else:
        # lowest_at_face: the poorest outsider's value per point at face
        lowest_at_face = value_per_point_at_face[outsiders].min()
        # highest_at_face: the richest outsider's value per point at face
        highest_at_face = value_per_point_at_face[outsiders].max()
        # lowest_at_cash_value: the poorest outsider's value per point at cash value
        lowest_at_cash_value = value_per_point_at_cash_value[outsiders].min()
        # highest_at_cash_value: the richest outsider's value per point at cash value
        highest_at_cash_value = value_per_point_at_cash_value[outsiders].max()
    # transfer_at_face: what the workers hold above everyone's value per point, cash at face (Pi)
    transfer_at_face = make_transfer(wealth_at_face, points, workers)
    # transfer_at_cash_value: the same with cash at cash_value
    transfer_at_cash_value = make_transfer(wealth_at_cash_value, points, workers)
    # top_at_face: True for the people in the top group by wealth at face
    top_at_face = make_top_group(wealth_at_face, top_group)
    # top_at_cash_value: True for the people in the top group by wealth at cash value
    top_at_cash_value = make_top_group(wealth_at_cash_value, top_group)
    return {
        # the spread of points
        "gini_points": make_gini(points),
        "top_share_points": make_top_share(points, top_group),
        # the value per point of the workers, the outsiders and everyone, and the workers' premium
        "workers_value_per_point_at_face": group_table.loc["workers", "value_per_point_at_face"],
        "workers_value_per_point_at_cash_value": group_table.loc["workers", "value_per_point_at_cash_value"],
        "outsiders_value_per_point_at_face": group_table.loc["outsiders", "value_per_point_at_face"],
        "outsiders_value_per_point_at_cash_value": group_table.loc["outsiders", "value_per_point_at_cash_value"],
        "everyone_value_per_point_at_face": group_table.loc["everyone", "value_per_point_at_face"],
        "everyone_value_per_point_at_cash_value": group_table.loc["everyone", "value_per_point_at_cash_value"],
        "workers_over_outsiders_at_face": divide_or_nan(group_table.loc["workers", "value_per_point_at_face"],
                                                        group_table.loc["outsiders", "value_per_point_at_face"]),
        "workers_over_outsiders_at_cash_value": divide_or_nan(group_table.loc["workers", "value_per_point_at_cash_value"],
                                                              group_table.loc["outsiders", "value_per_point_at_cash_value"]),
        # the poorest and the richest outsider per point
        "lowest_outsider_value_per_point_at_face": lowest_at_face,
        "highest_outsider_value_per_point_at_face": highest_at_face,
        "lowest_outsider_value_per_point_at_cash_value": lowest_at_cash_value,
        "highest_outsider_value_per_point_at_cash_value": highest_at_cash_value,
        # the transfer to the workers and its share of the outsiders' wealth
        "transfer_to_workers_at_face": transfer_at_face,
        "transfer_to_workers_at_cash_value": transfer_at_cash_value,
        "transfer_share_of_outsiders_at_face": divide_or_nan(transfer_at_face, wealth_at_face[outsiders].sum()),
        "transfer_share_of_outsiders_at_cash_value": divide_or_nan(transfer_at_cash_value,
                                                                   wealth_at_cash_value[outsiders].sum()),
        # the Ginis and top shares of wealth, and the share of workers in the top group
        "gini_wealth_at_face": make_gini(wealth_at_face),
        "gini_wealth_at_cash_value": make_gini(wealth_at_cash_value),
        "top_share_wealth_at_face": make_top_share(wealth_at_face, top_group),
        "top_share_wealth_at_cash_value": make_top_share(wealth_at_cash_value, top_group),
        "workers_share_of_top_at_face": workers[top_at_face].mean(),
        "workers_share_of_top_at_cash_value": workers[top_at_cash_value].mean(),
    }


def make_system_measures(stakes, first_price, cash_raised, state_cash, citizens_cash, point_cash_price, held_point_value,
                         point_value, cash_value, workers_payment, workers_shares_value, priced_before_points_share):
    """The 13 system measures by name: who owns the firms at first prices, the cash raised and where it went, what a point fetches and what workers pay."""
    # total: all firms at first prices (sum of p0_j)
    total = first_price.sum()
    return {
        # each owner's share of all firms at first prices
        "owned_by_investors": (stakes["investors"] * first_price).sum() / total,
        "owned_by_workers": (stakes["workers"] * first_price).sum() / total,
        "owned_by_citizens": (stakes["citizens"] * first_price).sum() / total,
        "owned_by_funds": (stakes["funds"] * first_price).sum() / total,
        "owned_by_state": (stakes["state"] * first_price).sum() / total,
        # the cash raised, the state's part and the citizens' part, over all firms at first prices
        "cash_raised_share": cash_raised / total,
        "state_cash_share": state_cash / total,
        "citizens_cash_share": citizens_cash / total,
        # what a point fetches in cash, against its full value and against holding it
        "cash_for_a_point_over_point_value": point_cash_price / point_value,
        "sold_point_over_held_point_at_face": divide_or_nan(point_cash_price, held_point_value),
        "sold_point_over_held_point_at_cash_value": divide_or_nan(cash_value * point_cash_price, held_point_value),
        # what workers pay over what they get for it, and the share of firms priced before points are spent
        "workers_pay_over_value": divide_or_nan(workers_payment, workers_shares_value),
        "priced_before_points_share": priced_before_points_share,
    }
