"""The charts of the notebook, one function each: it draws one chart from what it is given and shows it; it returns nothing and never saves a file."""

import numpy as np
import matplotlib.pyplot as plt

# BLUE: the whole population, and what is held after a step
BLUE = "#2a78d6"
# ORANGE: buyers and bought points, and a loss
ORANGE = "#eb6834"
# VIOLET: the firms and the main curve of a chart
VIOLET = "#6250d6"
# LIGHT_GRAY: connecting lines, and what came before a step
LIGHT_GRAY = "#c3c2b7"
# GRAY: reference marks and the lines of a plan
GRAY = "#898781"
# DARK_GRAY: dashed reference lines, the run's own mark and small labels
DARK_GRAY = "#52514e"
# GRID: the grid lines
GRID = "#e1e0d9"


def finish_axes(ax, grid_axis):
    """Gives one chart the shared look: a light grid on the named axis ("x", "y" or "both") below the marks, and no top or right border; returns nothing."""
    ax.grid(axis=grid_axis, color=GRID)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def plot_block_fill(firm_id, headcount, joiners_points_share, buyers_points_share, top_up_ratio, title):
    """Draws what fills each worker block, one bar per firm: the joiners' own points over the floor and the bought points on top, against the floor at 1; returns nothing."""
    # order: the array positions of the firms sorted by headcount, largest first
    order = np.argsort(-headcount, kind="stable")
    # labels: the firm ids in that order, for the axis
    labels = firm_id[order].astype(str)
    # own_points: the joiners' usable points over the floor, in that order (eta_j)
    own_points = joiners_points_share[order]
    # bought_points: the points bought over the floor, in that order (eta_j mu epsilon_j)
    bought_points = (joiners_points_share * top_up_ratio * buyers_points_share)[order]

    # One chart, laid out so the title and the key fit above it
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    # own_bars: the joiners' own points, from 0
    own_bars = ax.barh(labels, own_points, height=0.7, color=VIOLET)
    # bought_bars: the points bought, stacked on the joiners' own
    bought_bars = ax.barh(labels, bought_points, left=own_points, height=0.7, color=ORANGE)
    # floor_line: the floor; a block sells out when its bar reaches this line
    floor_line = ax.axvline(1, color=DARK_GRAY, linestyle="--", linewidth=1)
    ax.set_xlabel("Points bid over the floor, D / V")
    ax.set_ylabel("Firm id")
    # The largest firm on top
    ax.invert_yaxis()
    finish_axes(ax, "x")
    # The key sits above the chart, under its title, so it never covers a bar
    fig.legend([own_bars, bought_bars, floor_line], ["joiners' own points", "points bought", "the floor"],
               loc="outside upper left", ncol=3, frameon=False, alignment="left", title=title, title_fontsize=14)
    plt.show()


def plot_frontier(avg_value_per_point, workers_points_share, benchmark_blocks, benchmark_premiums, benchmark_outsiders,
                  run_premium, run_outsiders, title):
    """Draws the frontier between workers and outsiders: the curve r bar / (1 + psi (R - 1)), the floor benchmark of each worker block as a dot on it, and the run's own point; returns nothing."""
    # premiums: every premium to show that exists, the benchmark's and the run's
    premiums = [premium for premium in list(benchmark_premiums) + [run_premium] if np.isfinite(premium)]
    # left: the left end of the chart, a premium of 1 or the lowest one shown
    left = min(premiums + [1.0])
    # right: the right end of the chart, a little past the highest premium shown, at least 2
    right = 1.05 * max(premiums + [2.0])
    # curve_premiums: the premiums the curve is drawn at (R)
    curve_premiums = np.linspace(left, right, 200)
    # curve_outsiders: an outsider's value per point at each of them (r bar / (1 + psi (R - 1)))
    curve_outsiders = avg_value_per_point / (1 + workers_points_share * (curve_premiums - 1))

    # One chart
    fig, ax = plt.subplots(figsize=(9, 5.5))
    # What an outsider keeps when workers get no more than anyone else
    ax.axhline(avg_value_per_point, color=GRAY, linestyle="--", linewidth=1, label="everyone's value per point")
    ax.plot(curve_premiums, curve_outsiders, color=VIOLET, linewidth=2, zorder=2, label="the frontier")
    ax.scatter(benchmark_premiums, benchmark_outsiders, s=50, color=VIOLET, edgecolors="white", linewidths=1.2, zorder=3,
               label="at the floor alone, by worker block")
    # Each dot is named by its block
    for block, premium, outsiders in zip(benchmark_blocks, benchmark_premiums, benchmark_outsiders):
        ax.annotate(f"{block:.0%}", (premium, outsiders), xytext=(6, 6), textcoords="offset points", fontsize=9,
                    color=DARK_GRAY)
    ax.scatter(run_premium, run_outsiders, s=70, marker="X", color=DARK_GRAY, edgecolors="white", linewidths=0.8, zorder=4,
               label="the run")
    ax.set_xlim(left - 0.02 * (right - left), right)
    ax.set_xlabel("Workers' premium, R: a worker's value per point over an outsider's")
    ax.set_ylabel("An outsider's value per point")
    ax.set_title(title, loc="left")
    ax.legend(frameon=False, loc="lower left")
    finish_axes(ax, "both")
    fig.tight_layout()
    plt.show()
