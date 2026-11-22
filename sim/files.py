"""Writes a run's files: people, firms, the round 1 bids, the numbers, the round 2 demand curves and the plan curve."""

import pandas as pd


def make_numbers(params, results):
    """Numbers table of the run: one row per setting, then one per single result, with columns kind, name and value."""
    # setting_rows: one row per params key, in dict order; dtype=object keeps whole numbers whole
    setting_rows = pd.DataFrame({"kind": "setting", "name": list(params), "value": list(params.values())},
                                dtype=object)
    # result_rows: one row per results key, in dict order; dtype=object keeps whole numbers whole
    result_rows = pd.DataFrame({"kind": "result", "name": list(results), "value": list(results.values())},
                               dtype=object)
    return pd.concat([setting_rows, result_rows], ignore_index=True)


def save_run(run, prefix, params, results, people, firms, bids):
    """Writes the run's four files into the folder run, each name starting with prefix; returns nothing."""
    # numbers: the run's settings and its single results, one row each
    numbers = make_numbers(params, results)
    # Without the index, so every file holds exactly its table's columns; running again overwrites them
    people.to_csv(run / f"{prefix}people.csv", index=False)
    firms.to_csv(run / f"{prefix}firms.csv", index=False)
    bids.to_csv(run / f"{prefix}cash_auction_bids.csv", index=False)
    numbers.to_csv(run / f"{prefix}numbers.csv", index=False)


def save_worker_auction_curves(run, prefix, demand_curves, demand_curves_all):
    """Writes the round 2 demand curves, firm by firm and all firms together, into the folder run, each name starting with prefix; returns nothing."""
    # Without the index, so each file holds exactly its table's columns; running again overwrites them
    demand_curves.to_csv(run / f"{prefix}worker_auction_curves.csv", index=False)
    demand_curves_all.to_csv(run / f"{prefix}worker_auction_curves_all.csv", index=False)


def save_plan_curve(run, prefix, plan_curve):
    """Writes the round 2 plan curve, one row per planned crowding, into the folder run, its name starting with prefix; returns nothing."""
    # Without the index, so the file holds exactly the table's columns; running again overwrites it
    plan_curve.to_csv(run / f"{prefix}plan_curve.csv", index=False)
