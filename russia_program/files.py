"""Writes the Russian run's files and reads them back; the only module of this folder that touches files."""

import pandas as pd

from sim.files import parse_number

# TEXT_SETTINGS: the program settings whose values are words, kept as text when read back
TEXT_SETTINGS = ["home_by", "pooled_by"]
# WORLDS: the two worlds of every run, in the order of every table and file
WORLDS = ["equal_points", "our_points"]


def make_program_numbers(design_settings, program, record):
    """Numbers table of the Russian run: one row per design setting, per program setting and per record entry, with columns kind, name and value."""
    # design_rows: one row per design setting, in dict order; dtype=object keeps whole numbers whole
    design_rows = pd.DataFrame({"kind": "design_setting", "name": list(design_settings),
                                "value": list(design_settings.values())}, dtype=object)
    # program_rows: one row per program setting, in dict order
    program_rows = pd.DataFrame({"kind": "program_setting", "name": list(program), "value": list(program.values())},
                                dtype=object)
    # record_rows: one row per entry of the historical record, in dict order
    record_rows = pd.DataFrame({"kind": "record", "name": list(record), "value": list(record.values())}, dtype=object)
    return pd.concat([design_rows, program_rows, record_rows], ignore_index=True)


def save_russia_run(run, prefix, numbers, comparison, results, groups, variants, seeds, people, firms, report):
    """Writes the Russian run's eleven files into the folder run, each name starting with prefix; returns nothing."""
    # Without the index, so every file holds exactly its table's columns; running again overwrites them
    numbers.to_csv(run / f"{prefix}numbers.csv", index=False)
    comparison.to_csv(run / f"{prefix}comparison.csv", index=False)
    results.to_csv(run / f"{prefix}results.csv", index=False)
    groups.to_csv(run / f"{prefix}groups.csv", index=False)
    variants.to_csv(run / f"{prefix}variants.csv", index=False)
    seeds.to_csv(run / f"{prefix}seeds.csv", index=False)
    # The people and firms tables are dicts by world, one file each
    for world in WORLDS:
        people[world].to_csv(run / f"{prefix}people_{world}.csv", index=False)
        firms[world].to_csv(run / f"{prefix}firms_{world}.csv", index=False)
    (run / f"{prefix}report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")


def load_russia_run(run, prefix):
    """The Russian run's files read back from the folder run, the report aside: the settings, the record, the tables, and people and firms by world."""
    # paths: the file of each table, named as save_russia_run writes them
    paths = {"numbers": run / f"{prefix}numbers.csv", "comparison": run / f"{prefix}comparison.csv",
             "results": run / f"{prefix}results.csv", "groups": run / f"{prefix}groups.csv",
             "variants": run / f"{prefix}variants.csv", "seeds": run / f"{prefix}seeds.csv"}
    for world in WORLDS:
        paths[f"people_{world}"] = run / f"{prefix}people_{world}.csv"
        paths[f"firms_{world}"] = run / f"{prefix}firms_{world}.csv"
    # Every file must be there before any is read
    for path in paths.values():
        if not path.exists():
            raise ValueError(f"{path} is missing")
    # numbers: the numbers file with every value kept as its text, so an empty entry stays empty
    numbers = pd.read_csv(paths["numbers"], dtype={"value": str}, keep_default_na=False)
    # by_kind: the design settings, the program settings and the record, each by name in file order
    by_kind = {"design_setting": {}, "program_setting": {}, "record": {}}
    for kind, name, value in zip(numbers["kind"], numbers["name"], numbers["value"]):
        # A word setting stays text; every other value is turned back into its number
        if name in TEXT_SETTINGS:
            by_kind[kind][name] = value
        else:
            by_kind[kind][name] = parse_number(value)
    # people: the people table of each world
    people = {}
    # firms: the firms table of each world
    firms = {}
    for world in WORLDS:
        people[world] = pd.read_csv(paths[f"people_{world}"])
        firms[world] = pd.read_csv(paths[f"firms_{world}"])
    return {"design_settings": by_kind["design_setting"], "program": by_kind["program_setting"],
            "record": by_kind["record"], "comparison": pd.read_csv(paths["comparison"]),
            "results": pd.read_csv(paths["results"]), "groups": pd.read_csv(paths["groups"]),
            "variants": pd.read_csv(paths["variants"]), "seeds": pd.read_csv(paths["seeds"]), "people": people,
            "firms": firms}
