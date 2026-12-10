"""The charts of the notebook, one function each: it draws one chart from what it is given and shows it; it returns nothing and never saves a file."""

import numpy as np
import matplotlib.pyplot as plt

from sim.worker_auction import firm_totals
from sim.outcomes import make_lorenz_curve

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


def plot_points(people, title):
    """Draws the distribution of points, the whole population beside the insiders; returns nothing."""
    # bins: the same 80 bins for both charts, from 0 to the largest holding
    bins = np.linspace(0, people["points"].max(), 80)
    # insiders: True for each person who works in a firm of the pool
    insiders = people["insider"] == 1

    # Two charts side by side, sharing both axes so they compare directly
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True, sharey=True)

    # Left: the whole population
    left.hist(people["points"], bins=bins, density=True, color=BLUE, edgecolor="white", linewidth=0.8)
    left.set_title(f"Whole population ({len(people):,} people)", loc="left")
    left.set_ylabel("Density (share of people per point)")

    # Right: the insiders only
    right.hist(people.loc[insiders, "points"], bins=bins, density=True, color=ORANGE, edgecolor="white", linewidth=0.8)
    right.set_title(f"Insiders ({insiders.sum():,} people)", loc="left")

    # Same look for both charts
    for ax in (left, right):
        ax.set_xlabel("Points per person, B")
        finish_axes(ax, "y")

    fig.suptitle(title, x=0.06, ha="left", fontsize=14)
    fig.tight_layout()
    plt.show()


def plot_firms(firms, min_headcount, avg_book_per_worker, title):
    """Draws the firms of the pool, largest first: headcount, book value and book value per worker against its expected value; returns nothing."""
    # ranked: the firms sorted by headcount, largest first, so all three charts list them the same way
    ranked = firms.sort_values("headcount", ascending=False)
    # labels: the firm ids in that order, for the shared axis
    labels = ranked["firm_id"].astype(str)
    # book_per_worker: book value per worker of each firm, book_value / headcount
    book_per_worker = ranked["book_value"] / ranked["headcount"]

    # Three charts side by side, one bar per firm, sharing the list of firms
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(15, 6), sharey=True)

    # Left: headcount, with the smallest headcount allowed in the axis label
    left.barh(labels, ranked["headcount"], height=0.7, color=VIOLET)
    left.set_title("Headcount", loc="left")
    left.set_xlabel(f"L (smallest allowed: {min_headcount})")
    left.set_ylabel("Firm id")

    # Middle: book value, in thousands
    middle.barh(labels, ranked["book_value"] / 1000, height=0.7, color=VIOLET)
    middle.set_title("Book value (thousands)", loc="left")
    middle.set_xlabel("K")

    # Right: book value per worker, with its expected value avg_book_per_worker as a dashed line
    right.barh(labels, book_per_worker, height=0.7, color=VIOLET)
    right.axvline(avg_book_per_worker, color=DARK_GRAY, linestyle="--", linewidth=1,
                  label=f"κ = {avg_book_per_worker}")
    right.set_title("Book value per worker", loc="left")
    right.set_xlabel("K / L")
    right.legend(frameon=False)

    # Same look for all three charts, with the largest firm on top
    left.invert_yaxis()
    for ax in (left, middle, right):
        finish_axes(ax, "x")

    fig.suptitle(title, x=0.06, ha="left", fontsize=14)
    fig.tight_layout()
    plt.show()


def plot_cash_auction(firms, cash_block, title):
    """Draws round 1 firm by firm, largest first: headcount, investors, three values of the whole firm and its first price over book value; returns nothing."""
    # ranked: the firms sorted by headcount, largest first, the same order as the other firm charts
    ranked = firms.sort_values("headcount", ascending=False)
    # labels: the firm ids in that order, for the shared axis
    labels = ranked["firm_id"].astype(str)
    # winner_value: the whole firm at the winner's own value for the block
    winner_value = ranked["top_value"] / cash_block
    # price_over_book: first price over book value, the runner-up's multiple of the reserve
    price_over_book = ranked["first_price"] / ranked["book_value"]

    # Four charts side by side, one row per firm, sharing the list of firms
    fig, (size, crowd, worth, multiple) = plt.subplots(1, 4, figsize=(18, 6), sharey=True)

    # Headcount of each firm
    size.barh(labels, ranked["headcount"], height=0.7, color=VIOLET)
    size.set_title("Headcount", loc="left")
    size.set_ylabel("Firm id")

    # Investors bidding for each firm's cash block
    crowd.barh(labels, ranked["n_investors"], height=0.7, color=VIOLET)
    crowd.set_title("Investors", loc="left")

    # Three values of the whole firm, in thousands: the floor, the price paid and the winner's own value
    worth.hlines(labels, ranked["book_value"] / 1000, winner_value / 1000, color=LIGHT_GRAY, linewidth=2)
    worth.scatter(ranked["book_value"] / 1000, labels, s=40, color=GRAY, zorder=3, label="book value")
    worth.scatter(ranked["first_price"] / 1000, labels, s=40, color=VIOLET, zorder=3, label="first price")
    worth.scatter(winner_value / 1000, labels, s=40, facecolors="white", edgecolors=VIOLET, zorder=3,
                  label="winner's value")
    worth.set_title("Value of the firm (thousands)", loc="left")
    worth.legend(frameon=False, loc="lower right")

    # First price over book value, with 1, the floor, as a dashed line
    multiple.barh(labels, price_over_book, height=0.7, color=VIOLET)
    multiple.axvline(1, color=DARK_GRAY, linestyle="--", linewidth=1)
    multiple.set_title("First price over book value", loc="left")

    # Same look for all four charts, with the largest firm on top
    size.invert_yaxis()
    for ax in (size, crowd, worth, multiple):
        finish_axes(ax, "x")

    fig.suptitle(title, x=0.05, ha="left", fontsize=14)
    fig.tight_layout()
    plt.show()


def plot_price_by_investors(firms, title):
    """Draws each firm's first price over book value against how many investors bid for it, with the floor at 1; returns nothing."""
    # One chart: each firm's first price over book value against how many investors bid for it
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(firms["n_investors"], firms["first_price"] / firms["book_value"], s=50, color=VIOLET, zorder=3)
    ax.axhline(1, color=DARK_GRAY, linestyle="--", linewidth=1, label="the floor, 1")
    ax.set_xlabel("Investors bidding for the firm")
    ax.set_ylabel("First price over book value")
    ax.set_title(title, loc="left")
    ax.legend(frameon=False)
    finish_axes(ax, "both")
    fig.tight_layout()
    plt.show()


def plot_worker_auction(firms, people, value_over_cost, shares_sold, n_firms, worker_block, buy_line, point_value,
                        planned_crowding, title):
    """Draws round 2 firm by firm, largest first: what a point buys at the floor, the joiners who buy, the crowding and the share of the worker block sold; returns nothing."""
    # ranked: the firms sorted by headcount, largest first, the same order as the other firm charts
    ranked = firms.sort_values("headcount", ascending=False)
    # labels: the firm ids in that order, for the shared axis
    labels = ranked["firm_id"].astype(str)
    # order: the array positions of the firms in that order; firm j sits at position j - 1
    order = ranked["firm_id"].to_numpy() - 1
    # firm_id: the firm of each person as an array, 0 for no firm
    firm_id = people["firm_id"].to_numpy()
    # joiners_by_firm: joiners in each firm, in firm_id order
    joiners_by_firm = firm_totals(people["joins_round2"].to_numpy(), firm_id, n_firms)
    # buyers_by_firm: buyers in each firm, in firm_id order
    buyers_by_firm = firm_totals((people["points_bought_round2"] > 0).astype(int).to_numpy(), firm_id, n_firms)
    # buyer_share: share of each firm's joiners who buy points, 0 where nobody joins
    buyer_share = np.divide(buyers_by_firm, joiners_by_firm, out=np.zeros(n_firms), where=joiners_by_firm > 0)
    # block_sold: share of each firm's worker block its workers got, 1 for a block that sold out
    block_sold = shares_sold / worker_block

    # Four charts side by side, one row per firm, sharing the list of firms
    fig, (worth, buy, crowd, sold) = plt.subplots(1, 4, figsize=(18, 6), sharey=True)

    # What a point buys at the floor, over point_value, with the median joiner's buy line dashed
    worth.barh(labels, value_over_cost[order], height=0.7, color=VIOLET)
    worth.axvline(buy_line / point_value, color=DARK_GRAY, linestyle="--", linewidth=1,
                  label=f"buy line, {buy_line / point_value:.2f}")
    worth.set_title("What a point buys at the floor", loc="left")
    worth.set_xlabel("v / q*")
    worth.set_ylabel("Firm id")
    worth.legend(frameon=False)

    # Share of each firm's joiners who buy points
    buy.barh(labels, 100 * buyer_share[order], height=0.7, color=VIOLET)
    buy.set_title("Joiners who buy points (%)", loc="left")

    # Crowding: a line from 1 to each firm's crowding, the planned crowding dashed
    crowd.hlines(labels, 1, ranked["crowding"], color=LIGHT_GRAY, linewidth=2)
    crowd.scatter(ranked["crowding"], labels, s=40, color=VIOLET, zorder=3)
    crowd.axvline(planned_crowding, color=DARK_GRAY, linestyle="--", linewidth=1,
                  label=f"planned, {planned_crowding:.2f}")
    crowd.set_title("Crowding", loc="left")
    crowd.set_xlabel("k")
    crowd.legend(frameon=False, loc="upper center")

    # Share of each worker block sold, with the whole block dashed
    sold.barh(labels, 100 * block_sold[order], height=0.7, color=VIOLET)
    sold.axvline(100, color=DARK_GRAY, linestyle="--", linewidth=1)
    sold.set_title("Worker block sold (%)", loc="left")

    # Same look for all four charts, with the largest firm on top
    worth.invert_yaxis()
    for ax in (worth, buy, crowd, sold):
        finish_axes(ax, "x")

    fig.suptitle(title, x=0.05, ha="left", fontsize=14)
    fig.tight_layout()
    plt.show()


def plot_who_buys(people, floor_value_per_point, point_value, buy_line, n_joiners_round2, title):
    """Draws how joiners value a bought point at the floor, those who buy stacked on those who do not, against the buy line; returns nothing."""
    # joined: True for each person who takes part in round 2
    joined = (people["joins_round2"] == 1).to_numpy()
    # firm_id: the firm of each person as an array, 0 for no firm
    firm_id = people["firm_id"].to_numpy()
    # joiner_firm_value: the floor value per point of each joiner's firm; firm j's value sits at position j - 1
    joiner_firm_value = floor_value_per_point[firm_id[joined] - 1]
    # joiner_worth: each joiner's value of the share a point buys at the floor, over point_value (theta_i v_j / q*)
    joiner_worth = people["worker_value"].to_numpy()[joined] * joiner_firm_value / point_value
    # bought: True for each joiner who buys points, in the same order as joiner_worth
    bought = people["points_bought_round2"].to_numpy()[joined] > 0
    # line: the buy line over point_value, cash_value * planned_crowding, where joiners start to buy
    line = buy_line / point_value
    # top: the right end of the chart, the 99th percentile of joiner_worth, so a few very high values do not squash it
    top = np.quantile(joiner_worth, 0.99) if n_joiners_round2 > 0 else 2 * line
    # step: the width of one bar, a sixtieth of the range shown
    step = top / 60
    # bins: bars of that width with one edge exactly on the buy line, so no bar mixes buyers and the rest
    bins = line + step * np.arange(-np.ceil(line / step), np.ceil((top - line) / step) + 1)

    # One chart: how joiners value a bought point, buyers and the rest stacked, with the buy line dashed
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist([joiner_worth[~bought], joiner_worth[bought]], bins=bins, stacked=True,
            color=[LIGHT_GRAY, ORANGE], edgecolor="white", linewidth=0.5, label=["do not buy", "buy"])
    ax.axvline(line, color=DARK_GRAY, linestyle="--", linewidth=1, label=f"the buy line, {line:.2f}")
    ax.set_xlabel("Value of a point at the floor to the joiner, θ v / q* (a few very high values cut off)")
    ax.set_ylabel("Joiners")
    ax.set_title(title, loc="left")
    ax.legend(frameon=False)
    finish_axes(ax, "y")
    fig.tight_layout()
    plt.show()


def plot_demand_curves(demand_curves, firms, value_over_cost, floor_points, equilibrium_demand, crowding_grid,
                       planned_crowding, n_firms, title):
    """Draws every firm's demand for its worker block on one chart, darker where a point buys more of the firm, against supply, with each firm's equilibrium as a dot; returns nothing."""
    # plan_x: share of the block the run's bids take at the planned crowding, a point on each firm's curve (x_j(k hat))
    plan_x = np.divide(firms["demand_round2"].to_numpy(), planned_crowding * floor_points,
                       out=np.zeros(n_firms), where=floor_points > 0)
    # equilibrium_x: share of the block the equilibrium bids take at the equilibrium price, a point on the supply line
    equilibrium_x = np.minimum(1.0, np.divide(equilibrium_demand,
                                              firms["equilibrium_crowding_round2"].to_numpy() * floor_points,
                                              out=np.zeros(n_firms), where=floor_points > 0))
    # top: the highest crowding of the grid, 1 + top_up_ratio
    top = crowding_grid[-1]
    # y_room: room below and above the curves, a share of the grid's height, or a little room when the grid is crowding 1 alone
    y_room = 0.03 * (top - 1) if top > 1 else 0.05
    # x_left: the left edge of the chart, just left of every curve and of the plan points
    x_left = min(demand_curves["shares_wanted"].min(), plan_x.min(), 1.0) - 0.03
    # x_right: the right edge of the chart, just right of every curve and of the supply line
    x_right = max(demand_curves["shares_wanted"].max(), 1.0) + 0.03

    # One chart: every firm's demand, darker where a point buys more of the firm
    fig, ax = plt.subplots(figsize=(10, 6.5))
    # cmap: the violet scale, light to dark
    cmap = plt.colormaps["Purples"]
    # norm: places the lowest v_j / q* a third of the way into the scale, so its line stays visible on white
    norm = plt.Normalize(vmin=value_over_cost.min() - (value_over_cost.max() - value_over_cost.min()) / 2,
                         vmax=value_over_cost.max())
    # Darker curves are drawn last, so they sit on top
    for position in np.argsort(value_over_cost, kind="stable"):
        # curve: this firm's demand curve, crowding rising; firm j sits at position j - 1
        curve = demand_curves[demand_curves["firm_id"] == position + 1]
        ax.plot(curve["shares_wanted"], curve["crowding"], color=cmap(norm(value_over_cost[position])), linewidth=1.6,
                zorder=2)
    # Supply: the whole block at or above the floor price; at the floor the fund takes what the bids leave
    ax.plot([x_left, 1, 1], [1, 1, top], color=DARK_GRAY, linewidth=2, zorder=3)
    # The crowding every worker plans for
    ax.axhline(planned_crowding, color=GRAY, linestyle="--", linewidth=1, zorder=1)
    # points: each firm's equilibrium, where its curve meets supply, in the firm's shade
    points = ax.scatter(equilibrium_x, firms["equilibrium_crowding_round2"], c=value_over_cost, cmap=cmap, norm=norm,
                        s=50, edgecolors="white", linewidths=1.2, zorder=4,
                        label="the equilibrium,\nwhere demand meets supply")
    # Name the firms with the highest and the lowest value of a point, at the top of their curves
    for position in (value_over_cost.argmax(), value_over_cost.argmin()):
        # curve: this firm's demand curve, crowding rising
        curve = demand_curves[demand_curves["firm_id"] == position + 1]
        ax.annotate(f"firm {position + 1}", (curve["shares_wanted"].iloc[-1], curve["crowding"].iloc[-1]),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=9, color=DARK_GRAY)
    ax.text(1, top, "  supply: the whole block", va="top", ha="left", fontsize=9, color=DARK_GRAY)
    ax.text(x_left, 1, " floor: the fund takes what the bids leave", va="bottom", ha="left", fontsize=9,
            color=DARK_GRAY)
    ax.text(x_right, planned_crowding, f"the plan, k hat = {planned_crowding:.2f} ", va="bottom", ha="right",
            fontsize=9, color=DARK_GRAY)
    # bar: the key to the shades, over the range of v_j / q* the firms have
    bar = fig.colorbar(points, ax=ax, pad=0.02)
    bar.ax.set_ylim(value_over_cost.min(), value_over_cost.max())
    bar.set_label("Value of a point at the floor, v / q*")
    ax.set_xlim(x_left, x_right)
    ax.set_ylim(1 - y_room, top + 2.5 * y_room)
    ax.set_xlabel("Share of the worker block the bids take, x = D / (k V)")
    ax.set_ylabel("Crowding k: the price over the floor price")
    ax.set_title(title, loc="left")
    ax.legend(frameon=False, loc="center right")
    finish_axes(ax, "both")
    fig.tight_layout()
    plt.show()


def plot_demand_by_firm(demand_curves, firms, value_over_cost, floor_points, equilibrium_demand, shares_sold,
                        worker_block, crowding_grid, planned_crowding, n_firms, title):
    """Draws each firm's demand curve in its own panel, from the highest value of a point at the floor to the lowest, with the plan's bids, what the run did and the equilibrium; returns nothing."""
    # plan_x: share of the block the run's bids take at the planned crowding, a point on each firm's curve (x_j(k hat))
    plan_x = np.divide(firms["demand_round2"].to_numpy(), planned_crowding * floor_points,
                       out=np.zeros(n_firms), where=floor_points > 0)
    # run_x: share of each firm's worker block its workers got in the run, a point on the supply line
    run_x = shares_sold / worker_block
    # equilibrium_x: share of the block the equilibrium bids take at the equilibrium price, a point on the supply line
    equilibrium_x = np.minimum(1.0, np.divide(equilibrium_demand,
                                              firms["equilibrium_crowding_round2"].to_numpy() * floor_points,
                                              out=np.zeros(n_firms), where=floor_points > 0))
    # top: the highest crowding of the grid, 1 + top_up_ratio
    top = crowding_grid[-1]
    # y_room: room below and above the curves, a share of the grid's height, or a little room when the grid is crowding 1 alone
    y_room = 0.03 * (top - 1) if top > 1 else 0.05
    # x_left: the left edge of the charts, just left of every curve and of the plan points
    x_left = min(demand_curves["shares_wanted"].min(), plan_x.min(), 1.0) - 0.03
    # x_right: the right edge of the charts, just right of every curve and of the supply line
    x_right = max(demand_curves["shares_wanted"].max(), 1.0) + 0.03

    # columns: panels per row
    columns = 5
    # rows: rows of panels, enough for every firm
    rows = int(np.ceil(n_firms / columns))
    # One panel per firm, sharing both axes
    fig, panels = plt.subplots(rows, columns, figsize=(3.3 * columns, 2.7 * rows), sharex=True, sharey=True,
                               squeeze=False, layout="constrained")
    for slot, position in enumerate(np.argsort(-value_over_cost, kind="stable")):
        # ax: this firm's panel
        ax = panels[slot // columns, slot % columns]
        # curve: this firm's demand curve, crowding rising; firm j sits at position j - 1
        curve = demand_curves[demand_curves["firm_id"] == position + 1]
        ax.plot(curve["shares_wanted"], curve["crowding"], color=VIOLET, linewidth=1.6, label="demand, x(k)")
        ax.plot([x_left, 1, 1], [1, 1, top], color=DARK_GRAY, linewidth=1.2, label="supply")
        ax.axhline(planned_crowding, color=GRAY, linestyle="--", linewidth=0.8, label="the plan, k hat")
        ax.scatter(plan_x[position], planned_crowding, s=42, facecolors="white", edgecolors=VIOLET, linewidths=1.4,
                   zorder=4, label="the plan's bids, at k hat")
        ax.scatter(equilibrium_x[position], firms["equilibrium_crowding_round2"].iloc[position], s=60, color=VIOLET,
                   edgecolors="white", linewidths=1.2, zorder=5, label="equilibrium")
        ax.scatter(run_x[position], firms["crowding"].iloc[position], s=44, marker="X", color=DARK_GRAY,
                   edgecolors="white", linewidths=0.8, zorder=6, label="what the run did")
        ax.set_title(f"firm {position + 1}: v / q* {value_over_cost[position]:.2f}", loc="left", fontsize=10)
        finish_axes(ax, "both")
    # Panels left over when n_firms does not fill the last row
    for slot in range(n_firms, rows * columns):
        panels[slot // columns, slot % columns].axis("off")
    panels[0, 0].set_xlim(x_left, x_right)
    panels[0, 0].set_ylim(1 - y_room, top + y_room)
    # handles, labels: one key for every panel, taken from the first
    handles, labels = panels[0, 0].get_legend_handles_labels()
    # The key sits above the panels, under the chart's title, so the two never overlap
    fig.legend(handles, labels, loc="outside upper left", ncol=6, frameon=False, alignment="left", title=title,
               title_fontsize=14)
    fig.supxlabel("Share of the worker block the bids take, x")
    fig.supylabel("Crowding k: the price over the floor price")
    plt.show()


def plot_demand_all(demand_curves_all, crowding_grid, planned_crowding, n_joiners_round2, n_buyers_equilibrium_round2,
                    total_unsold_equilibrium_round2, all_blocks, title):
    """Draws all firms together, every joiner planning for the same crowding: the joiners who buy and the worker blocks left to the fund at each crowding, against the equilibrium; returns nothing."""
    # top: the highest crowding of the grid, 1 + top_up_ratio
    top = crowding_grid[-1]
    # buyers_all: share of all joiners who buy at each crowding, in %
    buyers_all = 100 * demand_curves_all["buyers"] / max(n_joiners_round2, 1)
    # unsold_all: share of all worker blocks left to the fund at each crowding, in %
    unsold_all = 100 * demand_curves_all["unsold"] / all_blocks
    # buyers_level: share of all joiners who buy in equilibrium, every firm at its own k*_j, in %
    buyers_level = 100 * n_buyers_equilibrium_round2 / max(n_joiners_round2, 1)
    # unsold_level: share of all worker blocks left to the fund in equilibrium, in %
    unsold_level = 100 * total_unsold_equilibrium_round2 / all_blocks

    # Two charts side by side, sharing the crowding axis
    fig, (buy, left) = plt.subplots(1, 2, figsize=(13, 4.5), sharex=True)
    buy.plot(demand_curves_all["crowding"], buyers_all, color=VIOLET, linewidth=2)
    buy.axvline(planned_crowding, color=GRAY, linestyle="--", linewidth=1)
    buy.axhline(buyers_level, color=GRAY, linestyle=":", linewidth=1.2)
    buy.text(top, buyers_level, f"equilibrium, each firm at its own k*: {buyers_level:.1f}% ", va="bottom", ha="right",
             fontsize=9, color=DARK_GRAY)
    buy.text(planned_crowding, buyers_all.min(), f" the plan, k hat = {planned_crowding:.2f}", va="bottom", ha="left",
             fontsize=9, color=DARK_GRAY)
    buy.set_title("Joiners who buy (%)", loc="left")
    left.plot(demand_curves_all["crowding"], unsold_all, color=VIOLET, linewidth=2)
    left.axvline(planned_crowding, color=GRAY, linestyle="--", linewidth=1)
    left.axhline(unsold_level, color=GRAY, linestyle=":", linewidth=1.2)
    left.text(top, unsold_level, f"equilibrium: {unsold_level:.1f}% ", va="bottom", ha="right", fontsize=9,
              color=DARK_GRAY)
    left.text(planned_crowding, unsold_all.max(), f" the plan, k hat = {planned_crowding:.2f}", va="top", ha="left",
              fontsize=9, color=DARK_GRAY)
    left.set_title("Worker blocks left to the fund (% of all)", loc="left")
    for ax in (buy, left):
        finish_axes(ax, "both")
    fig.supxlabel("Crowding every joiner plans for, k")
    fig.suptitle(title, x=0.05, ha="left", fontsize=14)
    fig.tight_layout()
    plt.show()


def plot_plan_curve(plan_curve, planned_crowding, total_value_lost_round2, best_planned_crowding,
                    value_lost_at_best_plan, title):
    """Draws every plan against the equilibrium, round 2 run again for each crowding every worker plans for: the value lost and the joiners who choose wrong; returns nothing."""
    # Two charts side by side, sharing the planned crowding axis
    fig, (lost, wrong) = plt.subplots(1, 2, figsize=(13, 4.5), sharex=True)
    lost.plot(plan_curve["planned_crowding"], plan_curve["value_lost"], color=VIOLET, linewidth=2, zorder=2,
              label="value lost at each plan")
    lost.axvline(planned_crowding, color=GRAY, linestyle="--", linewidth=1, zorder=1)
    lost.scatter(planned_crowding, total_value_lost_round2, s=64, marker="X", color=DARK_GRAY, edgecolors="white",
                 linewidths=0.8, zorder=4,
                 label=f"the plan, k hat = {planned_crowding:.2f}: {total_value_lost_round2:,.0f}")
    lost.scatter(best_planned_crowding, value_lost_at_best_plan, s=64, color=VIOLET, edgecolors="white",
                 linewidths=1.2, zorder=4,
                 label=f"best plan, k = {best_planned_crowding:.3f}: {value_lost_at_best_plan:,.0f}")
    lost.legend(loc="best", frameon=False, fontsize=9)
    lost.set_title("Value lost against the equilibrium", loc="left")
    wrong.plot(plan_curve["planned_crowding"], plan_curve["too_cautious"], color=VIOLET, linewidth=2,
               label="too cautious")
    wrong.plot(plan_curve["planned_crowding"], plan_curve["too_eager"], color=ORANGE, linewidth=2, label="too eager")
    wrong.axvline(planned_crowding, color=GRAY, linestyle="--", linewidth=1)
    wrong.legend(loc="best", frameon=False, fontsize=9)
    wrong.set_title("Joiners who choose wrong", loc="left")
    for ax in (lost, wrong):
        finish_axes(ax, "both")
    fig.supxlabel("Crowding every worker plans for, k, round 2 run again at each (dashed: the plan, k hat)")
    fig.suptitle(title, x=0.05, ha="left", fontsize=14)
    fig.tight_layout()
    plt.show()


def plot_run_against_equilibrium(firms, value_over_cost, firm_value_lost_share, planned_crowding, n_firms, title):
    """Draws the run against the equilibrium firm by firm, from the highest value of a point at the floor down: the crowding, the value lost and the joiners' net value; returns nothing."""
    # order: the firms from the highest value of a point at the floor down; firm j sits at position j - 1
    order = np.argsort(-value_over_cost, kind="stable")
    # firm_rows: one row per firm in that order, the first firm at the top
    firm_rows = np.arange(n_firms)
    # run_crowding: each firm's crowding in the run, in that order (k_j)
    run_crowding = firms["crowding"].to_numpy()[order]
    # equilibrium_crowding: each firm's equilibrium crowding, in that order (k*_j)
    equilibrium_crowding = firms["equilibrium_crowding_round2"].to_numpy()[order]
    # lost_share: each firm's value lost over its equilibrium buyer surplus, in %, in that order
    lost_share = 100 * firm_value_lost_share[order]
    # lost_value: each firm's value lost, in that order
    lost_value = firms["value_lost_round2"].to_numpy()[order]
    # firm_change: how much more net value each firm's joiners have in the run than in equilibrium, in that order
    firm_change = (firms["net_value_round2"] - firms["equilibrium_net_value_round2"]).to_numpy()[order]

    # Three charts side by side, one row per firm, sharing the list of firms
    fig, (crowd, share, change) = plt.subplots(1, 3, figsize=(15, 0.38 * n_firms + 1.8), sharey=True,
                                               layout="constrained", gridspec_kw={"width_ratios": [1.3, 1, 1]})
    crowd.hlines(firm_rows, np.minimum(run_crowding, equilibrium_crowding),
                 np.maximum(run_crowding, equilibrium_crowding), color=LIGHT_GRAY, linewidth=2.5, zorder=1)
    crowd.axvline(planned_crowding, color=GRAY, linestyle="--", linewidth=1, zorder=0, label="the plan, k hat")
    crowd.scatter(equilibrium_crowding, firm_rows, s=60, color=VIOLET, edgecolors="white", linewidths=1.2, zorder=3,
                  label="equilibrium, k*")
    crowd.scatter(run_crowding, firm_rows, s=48, marker="X", color=DARK_GRAY, edgecolors="white", linewidths=0.8,
                  zorder=4, label="the run, k")
    crowd.set_yticks(firm_rows, [f"firm {position + 1}" for position in order])
    crowd.set_ylabel("Firms, from the highest value of a point at the floor down")
    crowd.invert_yaxis()
    crowd.set_title("Crowding, the price over the floor price", loc="left", fontsize=11)
    share.barh(firm_rows, lost_share, height=0.62, color=VIOLET)
    # Each bar's label is the firm's value lost
    for row in firm_rows:
        share.text(lost_share[row], row, f" {lost_value[row]:,.1f}", va="center", ha="left", fontsize=8,
                   color=DARK_GRAY)
    share.set_xlim(0, 1.3 * max(lost_share.max(), 1))
    share.set_title("Value lost, % of equilibrium buyer surplus", loc="left", fontsize=11)
    share.set_xlabel("bar labels: value lost")
    change.barh(firm_rows, firm_change, height=0.62, color=np.where(firm_change >= 0, VIOLET, ORANGE))
    change.axvline(0, color=DARK_GRAY, linewidth=0.8)
    change.set_title("Joiners' net value, run - equilibrium", loc="left", fontsize=11)
    for ax in (crowd, share, change):
        finish_axes(ax, "x")
    # handles, labels: the key to the crowding panel's marks
    handles, labels = crowd.get_legend_handles_labels()
    # The key sits above the panels, under the chart's title, so the two never overlap
    fig.legend(handles, labels, loc="outside upper left", ncol=3, frameon=False, alignment="left", title=title,
               title_fontsize=14)
    plt.show()


def plot_who_gains(who_gains, title):
    """Draws who gains and who loses: each group of joiners, by whether they buy in the run and in equilibrium, with its net value in the run against equilibrium; returns nothing."""
    # group_rows: one row per group of who_gains, the first at the top
    group_rows = np.arange(len(who_gains))
    # group_change: how much more net value each group has in the run than in equilibrium, in % of its equilibrium net value
    group_change = 100 * who_gains["change_share"].to_numpy()
    # span: the width the bars cover, 0 included, at least 1 so an empty chart still has a width
    span = max(group_change.max(), 0) - min(group_change.min(), 0) or 1.0

    # One chart, one bar per group
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.barh(group_rows, group_change, height=0.6, color=np.where(group_change >= 0, VIOLET, ORANGE))
    ax.axvline(0, color=DARK_GRAY, linewidth=0.8)
    # Each bar's label is the group's size and its change in net value
    for row in group_rows:
        # side: the label sits past the end of its bar, right of a gain and left of a loss
        side = "left" if group_change[row] >= 0 else "right"
        ax.text(group_change[row], row,
                f"  {who_gains['joiners'].iloc[row]:,} joiners, {who_gains['change'].iloc[row]:+,.1f}  ",
                va="center", ha=side, fontsize=9, color=DARK_GRAY)
    ax.set_yticks(group_rows, list(who_gains.index))
    ax.invert_yaxis()
    ax.set_xlim(min(group_change.min(), 0) - 0.45 * span, max(group_change.max(), 0) + 0.45 * span)
    ax.set_xlabel("Net value in the run against equilibrium, % of the group's net value in equilibrium")
    ax.set_title(title, loc="left")
    finish_axes(ax, "x")
    fig.tight_layout()
    plt.show()


def plot_settlement(settlement_by_group, points_issued_by_group, point_value, title):
    """Draws each group's points and cash per point issued, after round 2 and after the settlement, one pair of bars per group; returns nothing."""
    # group_rows: one row per group of the settlement, the first at the top
    group_rows = np.arange(len(settlement_by_group))
    # held_per_point: each group's held points per point issued after round 2; 0 for an empty group
    held_per_point = np.divide(settlement_by_group["points_held_before"].to_numpy(), points_issued_by_group,
                               out=np.zeros(len(settlement_by_group)), where=points_issued_by_group > 0)
    # cash_before_in_q: each group's cash after round 2 per point issued, in units of point_value; 0 for an empty group
    cash_before_in_q = np.divide(settlement_by_group["cash_before"].to_numpy(), point_value * points_issued_by_group,
                                 out=np.zeros(len(settlement_by_group)), where=points_issued_by_group > 0)
    # height: the thickness of each bar, two bars per group
    height = 0.38

    # Two charts side by side, one pair of bars per group: after round 2 in gray, after the settlement in blue
    fig, (points_panel, cash_panel) = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
    points_panel.barh(group_rows - height / 2, held_per_point, height=height, color=LIGHT_GRAY,
                      label="held after round 2")
    points_panel.barh(group_rows + height / 2, settlement_by_group["fund_points_per_point"], height=height, color=BLUE,
                      label="in the fund after the settlement")
    points_panel.set_title("Points per point issued", loc="left")
    cash_panel.barh(group_rows - height / 2, cash_before_in_q, height=height, color=LIGHT_GRAY, label="after round 2")
    cash_panel.barh(group_rows + height / 2, settlement_by_group["cash_per_point_in_q"], height=height, color=BLUE,
                    label="after the settlement, q* for each point given up")
    cash_panel.set_title("Cash per point issued, in units of q*", loc="left")
    # Each bar's label is its value; the same look for both charts
    for panel, before, after in (
            (points_panel, held_per_point, settlement_by_group["fund_points_per_point"].to_numpy()),
            (cash_panel, cash_before_in_q, settlement_by_group["cash_per_point_in_q"].to_numpy())):
        for row in group_rows:
            panel.text(before[row], row - height / 2, f" {before[row]:.4f}", va="center", ha="left", fontsize=8,
                       color=DARK_GRAY)
            panel.text(after[row], row + height / 2, f" {after[row]:.4f}", va="center", ha="left", fontsize=8,
                       color=DARK_GRAY)
        panel.set_xlim(0, 1.3 * max(before.max(), after.max(), 0.01))
        panel.legend(loc="best", frameon=False, fontsize=9)
        finish_axes(panel, "x")
    points_panel.set_yticks(group_rows, list(settlement_by_group.index))
    points_panel.invert_yaxis()
    fig.suptitle(title, x=0.05, ha="left", fontsize=14)
    fig.tight_layout()
    plt.show()


def plot_lorenz(people, gini_points, gini_wealth_at_face, gini_wealth_at_cash_value, title):
    """Draws the Lorenz curves of points at issue and of wealth both ways, each with its Gini, the whole curve beside the richest fifth up close; returns nothing."""
    # lorenz_curves: what each curve measures, its values, its Gini, its color and its line
    lorenz_curves = {
        "points at issue": (people["points"].to_numpy(), gini_points, GRAY, "--"),
        "wealth, cash at face": (people["wealth_at_face"].to_numpy(), gini_wealth_at_face, VIOLET, "-"),
        "wealth, cash at cash_value": (people["wealth_at_cash_value"].to_numpy(), gini_wealth_at_cash_value, ORANGE,
                                       "-"),
    }

    # Two charts side by side: the whole curve, and the richest fifth up close
    fig, (whole, richest) = plt.subplots(1, 2, figsize=(13, 5.5))
    for label, (values, gini, color, line) in lorenz_curves.items():
        # lorenz: the Lorenz curve of these values
        lorenz = make_lorenz_curve(values)
        for panel in (whole, richest):
            panel.plot(lorenz["people_share"], lorenz["value_share"], color=color, linestyle=line, linewidth=2,
                       label=f"{label}: Gini {gini:.3f}")
    for panel in (whole, richest):
        panel.plot([0, 1], [0, 1], color=DARK_GRAY, linestyle=":", linewidth=1, label="everyone equal")
        panel.set_xlabel("share of people, from the poorest up")
        finish_axes(panel, "both")
    whole.set_ylabel("share of the total they hold")
    whole.set_xlim(0, 1)
    whole.set_ylim(0, 1)
    whole.set_title("The whole curve", loc="left")
    whole.legend(loc="upper left", frameon=False, fontsize=9)
    richest.set_xlim(0.8, 1)
    richest.set_ylim(0.5, 1)
    richest.set_title("The richest fifth", loc="left")
    fig.suptitle(title, x=0.05, ha="left", fontsize=14)
    fig.tight_layout()
    plt.show()
