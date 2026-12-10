"""The charts of the scenarios notebook, one function each: it draws one chart from what it is given and shows it; it returns nothing and never saves a file."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter

from sim.plots import BLUE, ORANGE, VIOLET, DARK_GRAY, finish_axes
from russia_program.pipeline import SYSTEMS

# SYSTEM_COLORS: the colour of each system, the same in every chart
SYSTEM_COLORS = {"design": BLUE, "russia_as_designed": ORANGE, "russia_as_it_turned_out": VIOLET}
# SYSTEM_LABELS: the words for each system in a key
SYSTEM_LABELS = {"design": "the design", "russia_as_designed": "Russia as designed",
                 "russia_as_it_turned_out": "Russia as it turned out"}
# PERCENT_MEASURES: the measures that are shares, shown in percent on their axis
PERCENT_MEASURES = ["worker_blocks_sold_share", "buyers_over_joiners", "workers_pay_over_value"]
# BAND_ALPHA: how strongly the band from the lowest to the highest seed is filled
BAND_ALPHA = 0.18
# SYSTEM_STEP: the distance between two systems' marks in one row of plot_cases, in rows
SYSTEM_STEP = 0.24
# LINE_TICKS: the most steps between ticks on the x axis of a line chart, so its labels never touch
LINE_TICKS = 6
# CASE_TICKS: the most steps between ticks on the value axis of a panel of plot_cases, which is narrow
CASE_TICKS = 4
# TICK_STEPS: the steps ticks may take, times a power of ten, so tick labels stay round
TICK_STEPS = [1, 2, 2.5, 5, 10]


def plot_seeds(rows, measures, labels, title):
    """Draws one scenario on every seed, one panel per measure: a dot per seed and a dashed line at the mean over the seeds, each system in its colour; returns nothing."""
    # systems: the systems the rows hold, in the order of SYSTEMS
    systems = [system for system in SYSTEMS if system in set(rows["system"])]
    # One panel per measure, side by side, each with its own y axis; laid out so the title and the key fit above them
    fig, panels = plt.subplots(1, len(measures), figsize=(4.4 * len(measures), 4.2), squeeze=False, layout="constrained")
    for ax, measure, label in zip(panels[0], measures, labels):
        for system in systems:
            # chosen: the rows of this system, one per seed
            chosen = rows[rows["system"] == system]
            ax.scatter(chosen["seed"], chosen[measure], s=30, color=SYSTEM_COLORS[system], zorder=3)
            ax.axhline(chosen[measure].mean(), color=SYSTEM_COLORS[system], linestyle="--", linewidth=1)
        ax.set_title(label, loc="left")
        # Seeds are whole numbers
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        # Values close together keep their own labels, never an offset above the axis
        ax.ticklabel_format(axis="y", useOffset=False)
        if measure in PERCENT_MEASURES:
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        finish_axes(ax, "y")
    fig.supxlabel("seed")
    # handles: one dot per system, then the mean
    handles = []
    for system in systems:
        handles.append(Line2D([], [], color=SYSTEM_COLORS[system], marker="o", linestyle="none",
                              label=f"{SYSTEM_LABELS[system]}, one dot per seed"))
    handles.append(Line2D([], [], color=DARK_GRAY, linestyle="--", linewidth=1, label="mean over the seeds"))
    # The key sits above the panels, under the chart's title, so it never covers a mark
    fig.legend(handles=handles, loc="outside upper left", ncol=len(handles), frameon=False, alignment="left",
               title=title, title_fontsize=14)
    plt.show()


def plot_sweep(setting_values, average, lowest, highest, measures, labels, base_value, x_label, title):
    """Draws one setting swept under the design, one panel per measure: the mean over the seeds with dots, a band from the lowest to the highest seed and the base dashed; returns nothing."""
    # One panel per measure, side by side, each with its own y axis; laid out so the title and the key fit above them
    fig, panels = plt.subplots(1, len(measures), figsize=(4.4 * len(measures), 4.2), squeeze=False, layout="constrained")
    for ax, measure, label in zip(panels[0], measures, labels):
        ax.fill_between(setting_values, lowest[measure].to_numpy(), highest[measure].to_numpy(), color=BLUE,
                        alpha=BAND_ALPHA, linewidth=0)
        ax.plot(setting_values, average[measure].to_numpy(), color=BLUE, marker="o", markersize=5, linewidth=2, zorder=3)
        ax.axvline(base_value, color=DARK_GRAY, linestyle="--", linewidth=1)
        ax.set_title(label, loc="left")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=LINE_TICKS, steps=TICK_STEPS))
        if measure in PERCENT_MEASURES:
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        finish_axes(ax, "both")
    fig.supxlabel(x_label)
    # handles: the mean, the band and the base
    handles = [Line2D([], [], color=BLUE, marker="o", markersize=5, linewidth=2, label="mean over the seeds"),
               Patch(color=BLUE, alpha=BAND_ALPHA, linewidth=0, label="lowest to highest seed"),
               Line2D([], [], color=DARK_GRAY, linestyle="--", linewidth=1, label="the base")]
    # The key sits above the panels, under the chart's title, so it never covers a mark
    fig.legend(handles=handles, loc="outside upper left", ncol=len(handles), frameon=False, alignment="left",
               title=title, title_fontsize=14)
    plt.show()


def plot_lines(x_values, tables, line_labels, colors, measures, labels, base_value, x_label, title):
    """Draws several lines per panel, one per table of means and one panel per measure, with the base dashed and one key for the whole chart; returns nothing."""
    # One panel per measure, side by side, each with its own y axis; laid out so the title and the key fit above them
    fig, panels = plt.subplots(1, len(measures), figsize=(4.4 * len(measures), 4.2), squeeze=False, layout="constrained")
    for ax, measure, label in zip(panels[0], measures, labels):
        for table, color in zip(tables, colors):
            # values: this line's mean at each x value
            values = table[measure].to_numpy()
            # A measure that does not exist for this line is not drawn
            if np.all(np.isnan(values)):
                continue
            ax.plot(x_values, values, color=color, marker="o", markersize=5, linewidth=2, zorder=3)
        ax.axvline(base_value, color=DARK_GRAY, linestyle="--", linewidth=1)
        ax.set_title(label, loc="left")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=LINE_TICKS, steps=TICK_STEPS))
        if measure in PERCENT_MEASURES:
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        finish_axes(ax, "both")
    fig.supxlabel(x_label)
    # handles: one per line, then the base
    handles = []
    for line_label, color in zip(line_labels, colors):
        handles.append(Line2D([], [], color=color, marker="o", markersize=5, linewidth=2, label=line_label))
    handles.append(Line2D([], [], color=DARK_GRAY, linestyle="--", linewidth=1, label="the base"))
    # The key sits above the panels, under the chart's title, so it never covers a line
    fig.legend(handles=handles, loc="outside upper left", ncol=len(handles), frameon=False, alignment="left",
               title=title, title_fontsize=14)
    plt.show()


def plot_cases(average, lowest, highest, measures, labels, title):
    """Draws scenarios that are not on a number line, one row each from the top: a dot at the mean and a line from the lowest to the highest seed, systems side by side; returns nothing."""
    # scenarios: the scenario names, in the order they first appear
    scenarios = list(average["scenario"].unique())
    # systems: the systems the tables hold, in the order of SYSTEMS
    systems = [system for system in SYSTEMS if system in set(average["system"])]
    # height: room for every row, a little more for each system beyond the first
    height = 1.4 + 0.36 * len(scenarios) * (1 + 0.25 * (len(systems) - 1))
    # One panel per measure, side by side, each with its own x axis and the rows shared
    fig, panels = plt.subplots(1, len(measures), figsize=(3.8 * len(measures) + 2.6, height), sharey=True,
                               squeeze=False, layout="constrained")
    for ax, measure, label in zip(panels[0], measures, labels):
        for number, system in enumerate(systems):
            # in_system: True for the rows of this system, in the same order in all three tables
            in_system = average["system"] == system
            # offset: this system's shift within a row, so the systems sit side by side around it
            offset = (number - (len(systems) - 1) / 2) * SYSTEM_STEP
            # positions: the row of each scenario this system has, shifted by its offset
            positions = np.array([scenarios.index(name) for name in average.loc[in_system, "scenario"]]) + offset
            ax.hlines(positions, lowest.loc[lowest["system"] == system, measure].to_numpy(),
                      highest.loc[highest["system"] == system, measure].to_numpy(), color=SYSTEM_COLORS[system],
                      linewidth=1.2)
            ax.scatter(average.loc[in_system, measure].to_numpy(), positions, s=36, color=SYSTEM_COLORS[system],
                       zorder=3)
        ax.set_title(label, loc="left")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=CASE_TICKS, steps=TICK_STEPS))
        # Values close together keep their own labels, never an offset beside the axis
        ax.ticklabel_format(axis="x", useOffset=False)
        if measure in PERCENT_MEASURES:
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
        finish_axes(ax, "x")
    # The scenario names on the first panel; the others share its rows, with the first scenario on top
    panels[0, 0].set_yticks(np.arange(len(scenarios)), scenarios)
    panels[0, 0].set_ylim(len(scenarios) - 0.5, -0.5)
    # A key only when more than one system is drawn; the title sits above the panels either way
    if len(systems) > 1:
        # handles: one dot per system, then the seeds' range
        handles = []
        for system in systems:
            handles.append(Line2D([], [], color=SYSTEM_COLORS[system], marker="o", linestyle="none",
                                  label=SYSTEM_LABELS[system]))
        handles.append(Line2D([], [], color=DARK_GRAY, linewidth=1.2, label="lowest to highest seed"))
        fig.legend(handles=handles, loc="outside upper left", ncol=len(handles), frameon=False, alignment="left",
                   title=title, title_fontsize=14)
    else:
        fig.suptitle(title, x=0.01, ha="left", fontsize=14)
    plt.show()
