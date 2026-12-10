"""Checks a saved scenarios run against the code that made it and against theory, recomputed from its files; changes nothing. From the repo root: venv/bin/python -m scenarios.check_scenarios runs/run_01_scenarios"""

import sys
from pathlib import Path

import numpy as np

from sim.files import load_run, parse_number
from sim.sizes import make_floor_benchmark
from russia_program.replay import replay_world, replay_design
from russia_program.pipeline import SYSTEMS
from russia_program.run_russia import PROGRAM
from scenarios.pipeline import DESIGN_MEASURES, run_design, run_scenario
from scenarios.files import load_scenarios

# RELATIVE_TOLERANCE: how close two floats must be to agree, relative to each value; rounding sits far below, and the two tolerances are the only numbers typed in
RELATIVE_TOLERANCE = 1e-9
# ABSOLUTE_TOLERANCE: how close two floats must be to agree, in absolute terms
ABSOLUTE_TOLERANCE = 1e-9

# NAME_COLUMNS: the columns that name a row, before its settings and its measures
NAME_COLUMNS = ["group", "scenario", "price_rule", "plan", "system"]


def agree(seen, expected):
    """True when two numbers or arrays agree within RELATIVE_TOLERANCE and ABSOLUTE_TOLERANCE, nan agreeing with nan."""
    # seen_array: what the run saved, as floats
    seen_array = np.asarray(seen, dtype=float)
    # expected_array: what the rule gives, as floats
    expected_array = np.asarray(expected, dtype=float)
    # Arrays of different shapes never agree; a single number is compared with every value
    if seen_array.ndim > 0 and expected_array.ndim > 0 and seen_array.shape != expected_array.shape:
        return False
    return bool(np.allclose(seen_array, expected_array, rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE, equal_nan=True))


def largest_gap(seen, expected):
    """One line naming the largest gap between seen and expected, the row it is in and both values there; rows count from 1."""
    # seen_array: what the run saved, as floats, at least one value
    seen_array = np.atleast_1d(np.asarray(seen, dtype=float)).ravel()
    # expected_array: what the rule gives, as floats; a single number is compared with every value
    expected_array = np.atleast_1d(np.asarray(expected, dtype=float)).ravel()
    if len(expected_array) == 1:
        expected_array = np.full(len(seen_array), expected_array[0])
    if len(seen_array) != len(expected_array):
        return f"{len(seen_array)} values against {len(expected_array)}"
    if len(seen_array) == 0:
        return "no values"
    if len(seen_array) == 1:
        return f"seen {seen_array[0]:.10g}, expected {expected_array[0]:.10g}"
    # both_nan: True where both are nan, which agree
    both_nan = np.isnan(seen_array) & np.isnan(expected_array)
    # gaps: the absolute gap in each row, 0 where both are nan and infinite where only one is
    gaps = np.where(both_nan, 0.0, np.abs(seen_array - expected_array))
    gaps = np.where(np.isnan(gaps), np.inf, gaps)
    # row: the position of the largest gap
    row = int(np.argmax(gaps))
    return f"largest gap {gaps[row]:.3g} at row {row + 1} (seen {seen_array[row]:.10g}, expected {expected_array[row]:.10g})"


def compare(label, seen, expected):
    """One part of a check: its label, whether seen and expected agree, and the largest gap between them."""
    return (label, agree(seen, expected), f"{label}: {largest_gap(seen, expected)}")


def exact(label, holds):
    """One part of a check that holds exactly or not at all: its label, whether it holds, and a detail naming it."""
    return (label, bool(holds), f"{label}: does not hold")


def report(section, name, holds, detail):
    """One row of the report: PASS or FAIL, the section, the check's name and, for a failing check, what differed."""
    if holds:
        return ("PASS", section, name, detail)
    return ("FAIL", section, name, detail)


def skipped(section, name, why):
    """One row of the report for a check that cannot run on this run: SKIP, the section, the check's name and why."""
    return ("SKIP", section, name, why)


def combine(section, name, parts):
    """One row for a check of several parts: PASS when every part holds, else FAIL naming each part that does not."""
    # failed: the detail of each part that does not hold
    failed = [detail for label, holds, detail in parts if not holds]
    return report(section, name, len(failed) == 0, "; ".join(failed))


def setting_values(scenarios, position, setting_names):
    """The settings of the saved row at a position, by name, each value a plain Python number or bool."""
    # settings: each setting of the row, in the order of the names
    settings = {}
    for name in setting_names:
        settings[name] = scenarios[name].iloc[position].item()
    return settings


def check_files(scenarios, numbers, n_seeds, measure_names):
    """Rows of the file checks: every scenario has every seed, and nothing is nan but by rule."""
    # design: True for each row of the design
    design = (scenarios["system"] == "design").to_numpy()
    # rows: one row per check of this section
    rows = []
    # wrong_seeds: each scenario and system whose seeds are not 1 to n_seeds once each
    wrong_seeds = []
    for (scenario, system), chosen in scenarios.groupby(["scenario", "system"], sort=False):
        if not np.array_equal(np.sort(chosen["seed"].to_numpy()), np.arange(1, n_seeds + 1)):
            wrong_seeds.append(f"{scenario} ({system})")
    # wrong_systems: each scenario whose systems are neither the design alone nor all three
    wrong_systems = []
    for scenario, chosen in scenarios.groupby("scenario", sort=False):
        # systems: this scenario's systems, in the order they first appear
        systems = list(chosen["system"].unique())
        if systems != ["design"] and systems != SYSTEMS:
            wrong_systems.append(scenario)
    # 1. every scenario has every seed
    rows.append(combine("files", "every scenario has every seed", [
        exact(f"each scenario has seeds 1 to n_seeds once per system; not so for {wrong_seeds}", len(wrong_seeds) == 0),
        exact(f"each scenario has the design alone or all three systems; not so for {wrong_systems}",
              len(wrong_systems) == 0),
        exact("n_scenarios is the number of different scenario names",
              parse_number(numbers["n_scenarios"]) == scenarios["scenario"].nunique()),
        exact("n_rows is the number of rows", parse_number(numbers["n_rows"]) == len(scenarios))]))
    # nan_in_design: the columns with a nan in some design row
    nan_in_design = [name for name in scenarios.columns if scenarios.loc[design, name].isna().any()]
    # other_columns: every column but the design's own measures
    other_columns = [name for name in scenarios.columns if name not in DESIGN_MEASURES]
    # nan_in_russia: the columns other than the design's own measures with a nan in some Russian row
    nan_in_russia = [name for name in other_columns if scenarios.loc[~design, name].isna().any()]
    # not_nan_in_russia: the design's own measures with a value in some Russian row
    not_nan_in_russia = [name for name in DESIGN_MEASURES if scenarios.loc[~design, name].notna().any()]
    # 2. no nan but by rule
    rows.append(combine("files", "no nan but by rule", [
        exact(f"no nan in a design row; nan in {nan_in_design}", len(nan_in_design) == 0),
        exact(f"in a Russian row nan only in the design's own measures; nan in {nan_in_russia}", len(nan_in_russia) == 0),
        exact(f"the design's own measures are nan in every Russian row; not so in {not_nan_in_russia}",
              len(not_nan_in_russia) == 0),
        exact(f"the measures follow the settings: {len(measure_names)} measure columns", len(measure_names) > 0)]))
    return rows


def check_code(scenarios, base_run, setting_names, measure_names):
    """Rows of the code checks: the twin of replay_design, every scenario's first seed run again, and the base repeated."""
    # rows: one row per check of this section
    rows = []
    # 3. the twin
    # base_settings: the base run's settings, its own seed among them
    base_settings = base_run["settings"]
    # world: the base run's world, replayed
    world = replay_world(base_settings)
    # design: replay_design on it
    design = replay_design(world, base_settings)
    # twin: run_design on it with the design's rules
    twin = run_design(world, base_settings, "floor", "planned")
    # parts_twin: the parts of check 3
    parts_twin = [exact("the same keys in the same order", list(twin) == list(design))]
    for name in design:
        # An array must be equal value for value, nan with nan; a number must be equal
        if isinstance(design[name], np.ndarray):
            parts_twin.append(exact(name, np.array_equal(twin[name], design[name], equal_nan=True)))
        else:
            parts_twin.append(exact(name, twin[name] == design[name]))
    parts_twin.append(compare("wealth_at_face against the base run's people file", twin["wealth_at_face"],
                              base_run["people"]["wealth_at_face"].to_numpy()))
    parts_twin.append(compare("wealth_at_cash_value against the base run's people file", twin["wealth_at_cash_value"],
                              base_run["people"]["wealth_at_cash_value"].to_numpy()))
    rows.append(combine("code", "the twin", parts_twin))
    # 4. the rows run again
    # parts_again: the parts of check 4, one per scenario
    parts_again = []
    for scenario, chosen in scenarios[scenarios["seed"] == 1].groupby("scenario", sort=False):
        # first: the position of the scenario's design row at seed 1
        first = scenarios.index.get_loc(chosen.index[0])
        # case: the scenario rebuilt from its saved row: its names, its settings, its rules and whether Russia ran on it
        case = {"group": chosen["group"].iloc[0], "scenario": scenario,
                "settings": setting_values(scenarios, first, setting_names), "price_rule": chosen["price_rule"].iloc[0],
                "plan": chosen["plan"].iloc[0], "with_russia": len(chosen) > 1}
        # fresh: the scenario's rows at seed 1, run again
        fresh = run_scenario(case, 1, PROGRAM)
        # fresh_measures: their measures, one row per system
        fresh_measures = np.array([[row[name] for name in measure_names] for row in fresh], dtype=float)
        parts_again.append(exact(f"{scenario}: the same systems",
                                 list(chosen["system"]) == [row["system"] for row in fresh]))
        parts_again.append(compare(scenario, chosen[measure_names].to_numpy(dtype=float), fresh_measures))
    rows.append(combine("code", "the rows run again", parts_again))
    # 5. the base repeats
    rows.append(check_base_repeats(scenarios, setting_names, measure_names))
    return rows


def check_base_repeats(scenarios, setting_names, measure_names):
    """The row of check 5: every design row with the rules and settings of the scenario named the base at its seed has exactly the base's measures."""
    # design: every design row
    design = scenarios[scenarios["system"] == "design"]
    # base: the base's design rows, by seed
    base = design[design["scenario"] == "the base"].set_index("seed")
    if len(base) == 0:
        return skipped("code", "the base repeats", "no scenario is named the base")
    # others: every design row of another scenario
    others = design[design["scenario"] != "the base"]
    # base_at_seed: the base's row at each other row's seed, in the other rows' order; a seed the base lacks gives nan
    base_at_seed = base.reindex(others["seed"].to_numpy())
    # keys: what makes two rows the same run besides the seed: the rules and every other setting
    keys = ["price_rule", "plan"] + [name for name in setting_names if name != "seed"]
    # same_run: True for each other row whose rules and settings are the base's at its seed
    same_run = np.all(others[keys].to_numpy() == base_at_seed[keys].to_numpy(), axis=1)
    if same_run.sum() == 0:
        return skipped("code", "the base repeats", "no design row repeats the base's rules and settings")
    # repeats: the names of the scenarios with such rows
    repeats = others.loc[same_run, "scenario"].unique()
    return combine("code", "the base repeats", [
        exact(f"{same_run.sum()} rows of {len(repeats)} scenarios have exactly the base's measures",
              np.array_equal(others.loc[same_run, measure_names].to_numpy(dtype=float),
                             base_at_seed.loc[same_run, measure_names].to_numpy(dtype=float), equal_nan=True))])


def check_theory(scenarios):
    """Rows of the theory checks: the frontier, everyone's value per point, the floor benchmark and the tender."""
    # design: the design rows
    design = scenarios[scenarios["system"] == "design"]
    # rows: one row per check of this section
    rows = []
    # 6. the frontier
    # psi: the workers' share of all points in each row
    psi = scenarios["workers_points_share"].to_numpy()
    # parts_frontier: the parts of check 6, at face and at cash value
    parts_frontier = []
    for way in ["at_face", "at_cash_value"]:
        parts_frontier.append(compare(f"everyone = psi workers + (1 - psi) outsiders, {way}",
                                      scenarios[f"everyone_value_per_point_{way}"].to_numpy(),
                                      psi * scenarios[f"workers_value_per_point_{way}"].to_numpy()
                                      + (1 - psi) * scenarios[f"outsiders_value_per_point_{way}"].to_numpy()))
    rows.append(combine("theory", "the frontier", parts_frontier))
    # 7. everyone's value per point
    # cash_block: each design row's cash block (a)
    cash_block = design["cash_block"].to_numpy()
    # payout_share: each design row's payout share (lambda_C)
    payout_share = design["payout_share"].to_numpy()
    rows.append(combine("theory", "everyone's value per point", [
        compare("at face, 1 - (1 - lambda_C) a", design["everyone_value_per_point_at_face"].to_numpy(),
                1 - (1 - payout_share) * cash_block),
        compare("at cash value, (1 - a) + lambda bar lambda_C a", design["everyone_value_per_point_at_cash_value"].to_numpy(),
                (1 - cash_block) + design["cash_value"].to_numpy() * payout_share * cash_block)]))
    # 8. the floor benchmark
    # at_floor: the design rows where every worker joins and nobody can buy
    at_floor = design[(design["join_chance"] == 1).to_numpy() & ~design["exchange_round2"].to_numpy(dtype=bool)]
    if len(at_floor) == 0:
        rows.append(skipped("theory", "the floor benchmark", "no design row has join_chance 1 with the exchange closed"))
    else:
        # outsiders_expected: the floor benchmark's outsiders' value per point in each such row
        outsiders_expected = []
        # workers_expected: the floor benchmark's workers' value per point in each such row
        workers_expected = []
        for position in range(len(at_floor)):
            # benchmark: the floor benchmark of this row's settings
            benchmark = make_floor_benchmark(at_floor["cash_block"].iloc[position], at_floor["worker_block"].iloc[position],
                                             at_floor["locked_share"].iloc[position], at_floor["payout_share"].iloc[position],
                                             at_floor["workers_points_share"].iloc[position])
            outsiders_expected.append(benchmark["outsiders_value_per_point"])
            workers_expected.append(benchmark["workers_value_per_point"])
        rows.append(combine("theory", "the floor benchmark", [
            compare(f"outsiders' value per point at face, {len(at_floor)} rows",
                    at_floor["outsiders_value_per_point_at_face"].to_numpy(), outsiders_expected),
            compare(f"workers' value per point at face, {len(at_floor)} rows",
                    at_floor["workers_value_per_point_at_face"].to_numpy(), workers_expected)]))
    # 9. the tender sells every block
    # tender: the design rows under the tender
    tender = design[design["price_rule"] == "tender"]
    if len(tender) == 0:
        rows.append(skipped("theory", "the tender sells every block", "no design row has the tender"))
    else:
        rows.append(combine("theory", "the tender sells every block", [
            exact(f"worker_blocks_sold_share is exactly 1 in {len(tender)} rows",
                  np.all(tender["worker_blocks_sold_share"].to_numpy() == 1))]))
    return rows


def main(arguments):
    """Exit code of a check of the scenarios folder named in arguments: 0 when every check passes, 1 when any fails, 2 without a folder."""
    if len(arguments) == 0:
        print("usage: venv/bin/python -m scenarios.check_scenarios runs/run_01_scenarios")
        return 2
    # folder: the run folder to check
    folder = Path(arguments[0])
    if not folder.is_dir():
        raise ValueError(f"{folder} is not a folder")
    # numbers_files: the files in the folder whose names end in numbers.csv; a run has exactly one
    numbers_files = sorted(path.name for path in folder.iterdir() if path.name.endswith("numbers.csv"))
    if len(numbers_files) != 1:
        raise ValueError(f"{folder} must hold exactly one file whose name ends in numbers.csv, not {len(numbers_files)}")
    # prefix: the start of every file name of the run, such as 1_
    prefix = numbers_files[0][:-len("numbers.csv")]
    # run: the scenarios run's files
    run = load_scenarios(folder, prefix)
    # scenarios: the saved scenarios table
    scenarios = run["scenarios"]
    # numbers: each entry of the numbers file by name, as its text
    numbers = dict(zip(run["numbers"]["name"], run["numbers"]["value"]))
    # n_seeds: the seeds every scenario was drawn on, 1 to n_seeds
    n_seeds = parse_number(numbers["n_seeds"])
    # base_run_number: the number of the run the base settings were read from
    base_run_number = parse_number(numbers["base_run_number"])
    # root: the repo root, the folder above this one
    root = Path(__file__).resolve().parents[1]
    # base_run: the base run, read back
    base_run = load_run(root / "runs" / f"run_{base_run_number:02d}", f"{base_run_number}_")
    # setting_names: the settings of every row, the base run's, in its order
    setting_names = list(base_run["settings"])
    # measure_names: every column after the names and the settings
    measure_names = list(scenarios.columns[len(NAME_COLUMNS) + len(setting_names):])
    if list(scenarios.columns[:len(NAME_COLUMNS) + len(setting_names)]) != NAME_COLUMNS + setting_names:
        raise ValueError(f"{folder} must start its columns with {NAME_COLUMNS} and the base run's settings")
    print(f"Checking {folder}: {scenarios['scenario'].nunique()} scenarios, {n_seeds} seeds, {len(scenarios)} rows")
    # rows: every check's row, section by section
    rows = (check_files(scenarios, numbers, n_seeds, measure_names) + check_code(scenarios, base_run, setting_names, measure_names)
            + check_theory(scenarios))
    for status, section, name, detail in rows:
        if status == "PASS":
            print(f"PASS  {section}: {name}")
        else:
            print(f"{status}  {section}: {name} ({detail})")
    # statuses: the status of every check, in order
    statuses = [row[0] for row in rows]
    print(f"{len(rows)} checks: {statuses.count('PASS')} pass, {statuses.count('FAIL')} fail, "
          f"{statuses.count('SKIP')} skipped")
    if statuses.count("FAIL") > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
