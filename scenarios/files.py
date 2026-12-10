"""Writes the scenarios' two files and reads them back: the scenarios table and the numbers; the only module of this folder that touches files."""

import pandas as pd


def make_scenario_numbers(scenario_settings, scenarios):
    """Numbers table of the scenarios: one row per setting, a list written as its values joined by one space, then n_scenarios and n_rows, with columns kind, name and value."""
    # values: each setting's value as written: a list as its values joined by one space, anything else as it is
    values = []
    for value in scenario_settings.values():
        if isinstance(value, list):
            values.append(" ".join(f"{item:g}" for item in value))
        else:
            values.append(value)
    # setting_rows: one row per setting, in dict order; dtype=object keeps whole numbers whole
    setting_rows = pd.DataFrame({"kind": "setting", "name": list(scenario_settings), "value": values}, dtype=object)
    # result_rows: the number of different scenarios and the number of rows
    result_rows = pd.DataFrame({"kind": "result", "name": ["n_scenarios", "n_rows"],
                                "value": [scenarios["scenario"].nunique(), len(scenarios)]}, dtype=object)
    return pd.concat([setting_rows, result_rows], ignore_index=True)


def save_scenarios(run, prefix, numbers, scenarios):
    """Writes the scenarios table and the numbers into the folder run, each name starting with prefix; returns nothing."""
    if scenarios.duplicated(["scenario", "seed", "system"]).any():
        raise ValueError("a scenario, seed and system appears more than once in the scenarios table")
    # Without the index, so every file holds exactly its table's columns; running again overwrites them
    scenarios.to_csv(run / f"{prefix}scenarios.csv", index=False)
    numbers.to_csv(run / f"{prefix}numbers.csv", index=False)


def load_scenarios(run, prefix):
    """The scenarios run's two files read back from the folder run, by table: scenarios, and numbers with every value as its text."""
    # paths: the file of each table, named as save_scenarios writes them
    paths = {"scenarios": run / f"{prefix}scenarios.csv", "numbers": run / f"{prefix}numbers.csv"}
    # Every file must be there before any is read
    for path in paths.values():
        if not path.exists():
            raise ValueError(f"{path} is missing")
    # numbers: the numbers file with every value kept as its text, so a list or an empty entry stays as written
    numbers = pd.read_csv(paths["numbers"], dtype={"value": str}, keep_default_na=False)
    return {"scenarios": pd.read_csv(paths["scenarios"]), "numbers": numbers}
