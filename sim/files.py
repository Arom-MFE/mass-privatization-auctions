"""Writes a run's files and reads them back: people, firms, the round 1 bids, the numbers, the round 2 demand curves and the plan curve."""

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


def parse_number(text):
    """Value of one numbers-file entry: True and False as bools, an empty entry (how a nan is written) as nan, a whole number as int, anything else as float."""
    # The numbers file writes a bool as True or False
    if text == "True" or text == "False":
        return text == "True"
    # The numbers file writes a nan as an empty entry
    if text == "":
        return float("nan")
    # A whole number is digits alone, with a minus sign in front when below 0
    if text.lstrip("-").isdigit():
        return int(text)
    return float(text)


def load_run(run, prefix):
    """The run's seven files read back from the folder run, by table: people, firms, bids, settings, results, demand_curves, demand_curves_all and plan_curve."""
    # paths: the file of each table, named as save_run, save_worker_auction_curves and save_plan_curve write them
    paths = {"people": run / f"{prefix}people.csv", "firms": run / f"{prefix}firms.csv",
             "bids": run / f"{prefix}cash_auction_bids.csv", "numbers": run / f"{prefix}numbers.csv",
             "demand_curves": run / f"{prefix}worker_auction_curves.csv",
             "demand_curves_all": run / f"{prefix}worker_auction_curves_all.csv",
             "plan_curve": run / f"{prefix}plan_curve.csv"}
    # Every file must be there before any is read
    for path in paths.values():
        if not path.exists():
            raise ValueError(f"{path} is missing")
    # tables: each table but the numbers; pandas 3.1.1 reads every float back exactly, older pandas can be one unit in the last place off (3.0.5 was, for about a quarter of them)
    tables = {}
    for name, path in paths.items():
        if name != "numbers":
            tables[name] = pd.read_csv(path)
    # numbers: the numbers file with every value kept as its text, so an empty entry stays empty
    numbers = pd.read_csv(paths["numbers"], dtype={"value": str}, keep_default_na=False)
    # settings: each setting by name, in file order
    settings = {}
    # results: each single result by name, in file order
    results = {}
    for kind, name, value in zip(numbers["kind"], numbers["name"], numbers["value"]):
        if kind == "setting":
            settings[name] = parse_number(value)
        else:
            results[name] = parse_number(value)
    return {"people": tables["people"], "firms": tables["firms"], "bids": tables["bids"], "settings": settings,
            "results": results, "demand_curves": tables["demand_curves"], "demand_curves_all": tables["demand_curves_all"],
            "plan_curve": tables["plan_curve"]}
