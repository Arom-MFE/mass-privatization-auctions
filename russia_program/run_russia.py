"""Runs Russia's voucher program and our design on the same world, with equal points and with our points, prints the report and saves the run. From the repo root: venv/bin/python -m russia_program.run_russia"""

from pathlib import Path

import numpy as np
import pandas as pd

from sim.files import load_run
from russia_program.files import WORLDS, make_program_numbers, save_russia_run
from russia_program.pipeline import (SYSTEMS, run_program, measure_program, make_program_results, run_world, make_variants,
                                     make_people_table, make_firms_table)

# Settings of the Russian program; each comment gives the symbol where there is one
PROGRAM = {
    # the design run to mirror and this run's number
    "design_run_number": 1,               # the notebook's run to mirror: runs/run_01 and its settings
    "run_number": 1,                      # names this run's folder, runs/run_01_russia, and starts every file name
    # the split of every firm
    "insider_block": 0.51,                # share sold to the firm's own workers at the closed subscription (w_R)
    "auction_block": 0.29,                # share sold for points in the voucher auction (c_R)
    "state_block": 0.20,                  # share the state keeps (s_R)
    # the closed subscription
    "price_over_book": 1.7,               # official price of the insider block over its book value (gamma)
    # the voucher market
    "sold_share": 0.25,                   # share of all points sold for cash (zeta_S)
    "fund_share": 0.25,                   # share of all points placed in the fund (zeta_F)
    "insider_buy_share": 0.0,             # share of the sold points bought with company money and bid by the firm's own workers (beta)
    "turned_out_insider_buy_share": 1.0,  # the same share in the run as it turned out
    # where points land
    "home_by": "headcount",               # an outsider's home firm is picked in proportion to this: headcount, book_value or first_price
    "pooled_by": "headcount",             # the fund's points and the sold points are spread over the firms in proportion to this
    # the averages
    "n_seeds": 20,                        # seeds 1 to n_seeds redraw the whole world for the averages
}
# The historical record the report prints next to the run; nothing in the run uses it
RECORD = {
    "discount_to_face": 0.60,              # vouchers fell to a 60% discount to face value
    "voucher_part_of_subscription": 0.20,  # share of the closed-subscription shares paid for with vouchers
    "insiders_low": 0.60,                  # managers' and employees' share of a typical firm, low end
    "insiders_high": 0.65,                 # the same, high end
    "outsiders": 0.20,                     # individuals' and voucher funds' share
    "state_low": 0.15,                     # the state's share, low end
    "state_high": 0.20,                    # the same, high end
}

# RELATIVE_TOLERANCE: how close the replay must come to the saved design run, relative to each value
RELATIVE_TOLERANCE = 1e-9
# ABSOLUTE_TOLERANCE: how close the replay must come to the saved design run, in absolute terms
ABSOLUTE_TOLERANCE = 1e-9

# HEADLINE_MEASURES: the measures of each world's headline, one row each
HEADLINE_MEASURES = ["workers_over_outsiders_at_face", "workers_over_outsiders_at_cash_value",
                     "outsiders_value_per_point_at_face", "lowest_outsider_value_per_point_at_face",
                     "highest_outsider_value_per_point_at_face", "gini_wealth_at_face", "gini_wealth_at_cash_value",
                     "top_share_wealth_at_face", "owned_by_workers", "owned_by_investors", "owned_by_state",
                     "state_cash_share", "workers_pay_over_value", "priced_before_points_share"]
# VARIANT_MEASURES: the rows of each world's variants table
VARIANT_MEASURES = ["workers_over_outsiders_at_face", "workers_over_outsiders_at_cash_value",
                    "outsiders_value_per_point_at_face", "lowest_outsider_value_per_point_at_face",
                    "highest_outsider_value_per_point_at_face", "gini_wealth_at_face", "gini_wealth_at_cash_value",
                    "top_share_wealth_at_face", "owned_by_workers", "owned_by_investors", "discount_to_face"]
# SEED_MEASURES: the measures averaged over the seeds
SEED_MEASURES = ["workers_over_outsiders_at_face", "workers_over_outsiders_at_cash_value",
                 "outsiders_value_per_point_at_face", "gini_wealth_at_face", "gini_wealth_at_cash_value",
                 "top_share_wealth_at_face", "owned_by_workers"]
# FIRM_COLUMNS: the firms columns summarized across the firms, after value_per_point over point_value
FIRM_COLUMNS = ["tender_share", "direct_demand", "fund_demand", "bought_demand", "demand", "investors_stake",
                "workers_stake", "citizens_stake", "funds_stake", "state_stake", "turned_out_investors_stake",
                "turned_out_workers_stake"]
# OWNERS: the owners of a firm in the record's comparison, each with the record's line next to it
OWNERS = ["workers", "citizens", "funds", "investors", "state"]


def check_run_settings(design_run_number, run_number, n_seeds):
    """Stops the run unless the design run number, the run number and n_seeds are whole numbers of at least 1; a bool is not one."""
    for name, value in [("design_run_number", design_run_number), ("run_number", run_number), ("n_seeds", n_seeds)]:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a whole number of at least 1, not {value}")


def check_design_run(design_run, design_folder):
    """Stops the run unless the design run's people and firms files hold the columns the replay is checked against."""
    for name in ["points", "firm_id", "wealth_at_face", "wealth_at_cash_value"]:
        if name not in design_run["people"].columns:
            raise ValueError(f"{design_folder} has no {name} column in its people file; run the whole notebook first")
    if "first_price" not in design_run["firms"].columns:
        raise ValueError(f"{design_folder} has no first_price column in its firms file; run the whole notebook first")


def make_world_settings(settings):
    """The settings of each world by name: equal_points with sigma_points 0, so everyone holds avg_points points, and our_points as saved."""
    return {"equal_points": {**settings, "sigma_points": 0.0}, "our_points": settings}


def check_replay(design_run, run, design_folder):
    """The five replay results by label, True where the replay of our design reproduces the saved design run; stops unless all hold."""
    # people: the design run's people table
    people = design_run["people"]
    # world: the replayed world
    world = run["world"]
    # design: our design replayed on it
    design = run["design"]
    # replay_checks: one result per label
    replay_checks = {
        "points": bool(np.allclose(world["points"], people["points"].to_numpy(), rtol=RELATIVE_TOLERANCE,
                                   atol=ABSOLUTE_TOLERANCE)),
        "who works where": bool(np.array_equal(world["firm_id"], people["firm_id"].to_numpy())),
        "first prices": bool(np.allclose(world["first_price"], design_run["firms"]["first_price"].to_numpy(),
                                         rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE)),
        "wealth at face": bool(np.allclose(design["wealth_at_face"], people["wealth_at_face"].to_numpy(),
                                           rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE)),
        "wealth at cash value": bool(np.allclose(design["wealth_at_cash_value"], people["wealth_at_cash_value"].to_numpy(),
                                                 rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE))}
    if not all(replay_checks.values()):
        raise ValueError(f"the replay of our design does not reproduce {design_folder}: {replay_checks}")
    return replay_checks


def make_comparison_table(runs):
    """Comparison table: one row per world and system, then the 37 measures."""
    # rows: one row per world and system, worlds in WORLDS order and systems in SYSTEMS order
    rows = []
    for world in WORLDS:
        for system in SYSTEMS:
            rows.append({"world": world, "system": system, **runs[world]["measured"][system]["measures"]})
    return pd.DataFrame(rows)


def make_results_table(runs):
    """Results table: one row per world and Russian run, then the run's 24 numbers."""
    # rows: one row per world and Russian run
    rows = []
    for world in WORLDS:
        # run: everything run on this world
        run = runs[world]
        # The Russian runs are every system after our design
        for system in SYSTEMS[1:]:
            rows.append({"world": world, "system": system,
                         **make_program_results(run["world"], run[system], run["measured"][system]["measures"],
                                                run["measured"]["design"]["measures"])})
    return pd.DataFrame(rows)


def make_groups_table(runs):
    """Groups table: every run's group table with world and system in front, one row per world, system and group."""
    # tables: one group table per world and system
    tables = []
    for world in WORLDS:
        for system in SYSTEMS:
            # table: a copy of the group table with its groups as a column
            table = runs[world]["measured"][system]["group_table"].reset_index()
            table.insert(0, "system", system)
            table.insert(0, "world", world)
            tables.append(table)
    return pd.concat(tables, ignore_index=True)


def make_variants_table(runs, world_settings, program):
    """Variants table: for each world and variant, the 37 measures of the Russian run with one thing changed, then its discount to face."""
    # rows: one row per world and variant
    rows = []
    for world in WORLDS:
        # run: everything run on this world
        run = runs[world]
        for name, rules in make_variants(program, run["russia_as_designed"]["outsider_share"]):
            # result: the Russian run with the variant's rules, on the same coins as the main run
            result = run_program(run["world"], run["draws"], rules, world_settings[world]["cash_value"])
            # measures: its 37 measures
            measures = measure_program(run["world"], result, world_settings[world])["measures"]
            rows.append({"world": world, "variant": name, **measures,
                         "discount_to_face": 1 - result["voucher_price"] / result["face_value"]})
    return pd.DataFrame(rows)


def make_seed_rows(world_settings, program, seed):
    """The seeds table's rows of one seed: the whole world redrawn with that seed, one row per world and system with the 37 measures."""
    # rows: one row per world and system
    rows = []
    for world in WORLDS:
        # run: everything run on this world, redrawn with the seed
        run = run_world({**world_settings[world], "seed": seed}, program)
        for system in SYSTEMS:
            rows.append({"seed": seed, "world": world, "system": system, **run["measured"][system]["measures"]})
    return rows


def make_seeds_table(world_settings, program):
    """Seeds table: for seed 1 to n_seeds, one row per world and system with the 37 measures."""
    # rows: every seed's rows, seeds rising
    rows = []
    for seed in range(1, program["n_seeds"] + 1):
        rows = rows + make_seed_rows(world_settings, program, seed)
    return pd.DataFrame(rows)


def format_number(value):
    """The text of one value in the report: a bool or a word as it is, an int with thousands separators, any other number with four decimals."""
    if isinstance(value, (bool, np.bool_, str)):
        return str(value)
    if isinstance(value, (int, np.integer)):
        return f"{value:,}"
    return f"{value:.4f}"


def table_lines(table):
    """The lines of a table printed with to_string, every value through format_number first."""
    return table.map(format_number).to_string().split("\n")


def side_by_side(comparison, world, names):
    """The given measures of one world, one row per measure and one column per system."""
    # rows: the world's comparison rows by system, in SYSTEMS order
    rows = comparison[comparison["world"] == world].set_index("system").loc[SYSTEMS, names]
    # Formatted first, so the transpose keeps every value's own format
    return rows.map(format_number).T


def summarize_firms(firms, point_value):
    """Spread across the firms of what a point buys over point_value, the tender shares, the demands and the stakes, one row per column."""
    # stats: the statistics to compute, in column order
    stats = ["count", "min", "max", "mean", "median", "std"]
    # table: one row of statistics per column summarized
    table = {"value_per_point_over_point_value": (firms["value_per_point"] / point_value).agg(stats)}
    for name in FIRM_COLUMNS:
        table[name] = firms[name].agg(stats)
    # summary: one row per column and one column per statistic
    summary = pd.DataFrame(table).T
    # Counts are whole firms
    summary["count"] = summary["count"].astype(int)
    return summary


def title_lines(design_folder, settings, program):
    """The report's title, the design run it mirrors and the program's settings."""
    # program_line: every program setting by name
    program_line = ", ".join(f"{name} {value}" for name, value in program.items())
    return ["Russia's voucher program against our design, on the same world",
            f"Design run {design_folder.name}: seed {settings['seed']}, {settings['n_people']:,} people, "
            f"{settings['n_firms']} firms, cash_value {settings['cash_value']}",
            f"Program: {program_line}"]


def record_lines(results, comparison, record):
    """The equal points run against the historical record: the discount to face, the vouchers' part of the subscription and who owns a firm."""
    # designed: the results of the equal points run as designed
    designed = results.set_index(["world", "system"]).loc[("equal_points", "russia_as_designed")]
    # owners: the equal points comparison rows of the two Russian runs, by system
    owners = comparison[comparison["world"] == "equal_points"].set_index("system")
    # record_text: the record's line next to each owner, in percent
    record_text = {"workers": f"insiders {100 * record['insiders_low']:g} to {100 * record['insiders_high']:g}",
                   "citizens": f"outsiders {100 * record['outsiders']:g}, citizens and funds together", "funds": "",
                   "investors": "", "state": f"state {100 * record['state_low']:g} to {100 * record['state_high']:g}"}
    # rows: one row per owner: its share of all firms in percent as designed and as it turned out, next to the record
    rows = []
    for owner in OWNERS:
        rows.append({"as_designed": f"{100 * owners.loc['russia_as_designed', f'owned_by_{owner}']:.2f}",
                     "as_it_turned_out": f"{100 * owners.loc['russia_as_it_turned_out', f'owned_by_{owner}']:.2f}",
                     "record": record_text[owner]})
    # table: the rows indexed by owner
    table = pd.DataFrame(rows, index=OWNERS)
    return ["Against the record, equal points",
            f"discount_to_face: {format_number(designed['discount_to_face'])} in the run, "
            f"{format_number(record['discount_to_face'])} in the record",
            f"voucher_part_of_subscription: {format_number(designed['voucher_part_of_subscription'])} in the run, "
            f"{format_number(record['voucher_part_of_subscription'])} in the record",
            "Who owns a firm, percent of all firms at first prices:"] + table_lines(table)


def cash_part_lines(results, comparison):
    """The cash part of the official price on equal points, in percent of the insider blocks' value, and the share of it that would match our design."""
    # by_run: the results by world and system
    by_run = results.set_index(["world", "system"])
    # designed: the results of the equal points run as designed
    designed = by_run.loc[("equal_points", "russia_as_designed")]
    # turned_out: the results of the equal points run as it turned out
    turned_out = by_run.loc[("equal_points", "russia_as_it_turned_out")]
    # design_premium: our design's workers over outsiders at face on equal points
    design_premium = comparison.set_index(["world", "system"]).loc[("equal_points", "design"), "workers_over_outsiders_at_face"]
    return ["The cash part of the official price, equal points",
            f"official_price_over_block_value: {100 * designed['official_price_over_block_value']:.2f}%",
            f"cash_part_over_block_value: {100 * designed['cash_part_over_block_value']:.2f}%",
            f"our design's workers_over_outsiders_at_face {format_number(design_premium)}; cash_part_to_match_design "
            f"{format_number(designed['cash_part_to_match_design'])} as designed and "
            f"{format_number(turned_out['cash_part_to_match_design'])} as it turned out"]


def gini_lines(variants, world):
    """Where the Gini of wealth at face of one world's Russian run comes from, from the variants: the insider block, where points land and selling below value."""
    # gini: each variant's Gini of wealth at face in this world
    gini = variants[variants["world"] == world].set_index("variant")["gini_wealth_at_face"]
    # table: the four steps, each with its Gini or its difference
    table = pd.DataFrame({"gini_wealth_at_face": [
        f"{gini['everyone_in_the_fund']:.4f}",
        f"{gini['no_voucher_market'] - gini['everyone_in_the_fund']:+.4f}",
        f"{gini['as_designed'] - gini['no_voucher_market']:+.4f}",
        f"{gini['as_designed']:.4f}"]},
        index=["the insider block alone (everyone_in_the_fund)",
               "plus the luck of where a point lands (no_voucher_market less everyone_in_the_fund)",
               "plus selling below value (as_designed less no_voucher_market)", "the run as designed"])
    return [f"Where the Gini of the Russian run comes from, {world}, cash at face"] + table_lines(table)


def seed_lines(seeds, n_seeds):
    """The mean, lowest and highest over the seeds of the seed measures, by world and system."""
    # rows: one row per world, system and measure
    rows = []
    for world in WORLDS:
        for system in SYSTEMS:
            # chosen: the seed rows of this world and system
            chosen = seeds[(seeds["world"] == world) & (seeds["system"] == system)]
            for name in SEED_MEASURES:
                rows.append({"world": world, "system": system, "measure": name, "mean": chosen[name].mean(),
                             "lowest": chosen[name].min(), "highest": chosen[name].max()})
    # table: the rows indexed by world, system and measure
    table = pd.DataFrame(rows).set_index(["world", "system", "measure"])
    return [f"Seeds 1 to {n_seeds}, the whole world redrawn: mean, lowest and highest"] + table_lines(table)


def make_report(design_folder, settings, program, record, replay_checks, runs, tables):
    """The report's lines, section by section, each after an empty line."""
    # comparison: the comparison table
    comparison = tables["comparison"]
    # results: the results table
    results = tables["results"]
    # variants: the variants table
    variants = tables["variants"]
    # groups: the groups table
    groups = tables["groups"]
    # measure_names: the 37 measures, in the comparison table's order
    measure_names = list(comparison.columns[2:])
    # lines: the report so far, starting with the title
    lines = [""] + title_lines(design_folder, settings, program)
    lines = lines + ["", "Replay of our design from sim"]
    for label, holds in replay_checks.items():
        lines.append(f"{label}: {format_number(holds)}")
    for world in WORLDS:
        lines = lines + ["", f"Headline, {world}"] + side_by_side(comparison, world, HEADLINE_MEASURES).to_string().split("\n")
    for world in WORLDS:
        lines = lines + ["", f"Comparison, {world}: every measure"]
        lines = lines + side_by_side(comparison, world, measure_names).to_string().split("\n")
    # own_numbers: the results formatted, then one column per world and system
    own_numbers = results.map(format_number).set_index(["world", "system"]).T
    lines = lines + ["", "The Russian runs' own numbers"] + own_numbers.to_string().split("\n")
    for world in WORLDS:
        # world_groups: this world's group rows, by system and group
        world_groups = groups[groups["world"] == world].drop(columns="world").set_index(["system", "group"])
        lines = lines + ["", f"Groups, {world}"] + table_lines(world_groups)
    for world in WORLDS:
        # firm_summary: the spread across this world's firms
        firm_summary = summarize_firms(tables["firms"][world], runs[world]["world"]["point_value"])
        lines = lines + ["", f"Firms, {world}: the voucher auctions across the firms"] + table_lines(firm_summary)
    lines = lines + [""] + record_lines(results, comparison, record)
    lines = lines + [""] + cash_part_lines(results, comparison)
    for world in WORLDS:
        lines = lines + [""] + gini_lines(variants, world)
    for world in WORLDS:
        # world_variants: this world's variant rows formatted, then one column per variant
        world_variants = variants[variants["world"] == world].set_index("variant")[VARIANT_MEASURES].map(format_number).T
        lines = lines + ["", f"Variants, {world}: the Russian run with one thing changed"]
        lines = lines + world_variants.to_string().split("\n")
    lines = lines + [""] + seed_lines(tables["seeds"], program["n_seeds"])
    return lines


def main(program, record):
    """Runs both worlds, builds every table, prints the report and saves the run; returns nothing."""
    check_run_settings(program["design_run_number"], program["run_number"], program["n_seeds"])
    # root: the repo root, the folder above this one
    root = Path(__file__).resolve().parents[1]
    # design_folder: the folder of the notebook's run to mirror
    design_folder = root / "runs" / f"run_{program['design_run_number']:02d}"
    # design_run: the notebook's run, read back
    design_run = load_run(design_folder, f"{program['design_run_number']}_")
    # settings: the design run's settings by name
    settings = design_run["settings"]
    check_design_run(design_run, design_folder)
    # world_settings: the settings of each world
    world_settings = make_world_settings(settings)
    # runs: everything run on each world
    runs = {}
    for world in WORLDS:
        runs[world] = run_world(world_settings[world], program)
    # replay_checks: whether the replay of our design reproduces the saved design run
    replay_checks = check_replay(design_run, runs["our_points"], design_folder)
    # people: the people table of each world
    people = {}
    # firms: the firms table of each world
    firms = {}
    for world in WORLDS:
        people[world] = make_people_table(runs[world])
        firms[world] = make_firms_table(runs[world])
    # tables: every table of the run by name
    tables = {"comparison": make_comparison_table(runs), "results": make_results_table(runs),
              "groups": make_groups_table(runs), "variants": make_variants_table(runs, world_settings, program),
              "seeds": make_seeds_table(world_settings, program), "firms": firms}
    # numbers: the settings and the record, one row each
    numbers = make_program_numbers(settings, program, record)
    # run: this run's folder, made if needed; running again overwrites its files
    run = root / "runs" / f"run_{program['run_number']:02d}_russia"
    run.mkdir(parents=True, exist_ok=True)
    # prefix: the start of every file name of the run
    prefix = f"{program['run_number']}_"
    # report: the report's lines, then where the run was saved
    report = make_report(design_folder, settings, program, record, replay_checks, runs, tables) + [
        "", f"Saved {settings['n_people']:,} people and {settings['n_firms']} firms for each world, "
            f"{len(tables['comparison'])} comparison rows, {len(tables['results'])} result rows, "
            f"{len(tables['groups'])} group rows, {len(tables['variants'])} variant rows, {len(tables['seeds'])} seed rows "
            f"and {len(numbers)} numbers to {run.relative_to(root)}"]
    print("\n".join(report))
    save_russia_run(run, prefix, numbers, tables["comparison"], tables["results"], tables["groups"], tables["variants"],
                    tables["seeds"], people, firms, report)


if __name__ == "__main__":
    main(PROGRAM, RECORD)
