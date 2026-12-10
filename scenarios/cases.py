"""The scenarios: each case the base settings with one thing changed, its name, its rules and whether Russia's program runs on it too."""

from sim.sizes import make_no_gift_block, make_block_for_deal


def change_settings(settings, changes):
    """A copy of the settings with the changes put in; when the cash or the worker block changes, the fund block takes the rest of the firm (s = 1 - a - w - c)."""
    for name in changes:
        if name not in settings:
            raise ValueError(f"{name!r} is not a setting")
        if name in ["seed", "fund_block", "public_block"]:
            raise ValueError(f"a scenario cannot change {name}: the seed is set per run and the fund block follows the other blocks")
    # changed: the settings with the changes put in, in the settings' order
    changed = {**settings, **changes}
    # The fund block takes what the other blocks leave; the rounding only removes the last-digit dust of the subtraction
    if "cash_block" in changes or "worker_block" in changes:
        changed["fund_block"] = round(1 - changed["cash_block"] - changed["worker_block"] - changed["public_block"], 12)
    return changed


def make_case(settings, group, scenario, changes, price_rule, plan, with_russia):
    """One case by name: its group, its scenario name, its settings with the changes put in, its price rule, its plan and whether Russia runs on it."""
    return {"group": group, "scenario": scenario, "settings": change_settings(settings, changes), "price_rule": price_rule,
            "plan": plan, "with_russia": with_russia}


def make_sweep(settings, group, prefix, setting, values, price_rule, plan, with_russia):
    """One case per value of one setting, each named by the prefix, the setting and the value."""
    # cases: one case per value, in the order given
    cases = []
    for value in values:
        cases.append(make_case(settings, group, f"{prefix}{setting} {value:g}", {setting: value}, price_rule, plan,
                               with_russia))
    return cases


def make_pairs(settings, group, first, first_values, second, second_values):
    """One case per pair of values of two settings, the first setting's values outside, under the design's rules, without Russia."""
    # cases: one case per pair, the second setting's values running inside the first's
    cases = []
    for first_value in first_values:
        for second_value in second_values:
            cases.append(make_case(settings, group, f"{first} {first_value:g}, {second} {second_value:g}",
                                   {first: first_value, second: second_value}, "floor", "planned", False))
    return cases


def make_block_rule_sweep(settings, group, insider_shares, target_deal, with_russia):
    """One case per share of workers, with the worker block set by the block rule for the target deal, w = delta (1 - a - phi) iota, under the design's rules."""
    # cases: one case per share of workers, in the order given
    cases = []
    for insider_share in insider_shares:
        # no_gift_block: the no-gift block with the share of workers standing in for psi, which nobody knows before the points are issued
        no_gift_block = make_no_gift_block(settings["cash_block"], settings["locked_share"], insider_share)
        # worker_block: the block the rule gives; the rounding only removes the last-digit dust of the products
        worker_block = round(make_block_for_deal(target_deal, no_gift_block), 12)
        cases.append(make_case(settings, group, f"block rule: insider_share {insider_share:g}",
                               {"insider_share": insider_share, "worker_block": worker_block}, "floor", "planned",
                               with_russia))
    return cases
