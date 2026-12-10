# Auction Design for Mass Privatization

Code for the paper "Auction Design for Mass Privatization": a simulator of a privatization program in which a state moves its firms into private hands through two auctions, an exchange and a fund, and of Russia's voucher program of 1992 to 1994 on the same economy.

## The design

Every citizen receives points, vouchers that can only buy shares. Every firm is split into blocks.

1. **Round 1, the cash auction.** A block of every firm (30% at the base settings) is sold for cash to one investor in an English auction. The price paid for the block prices the whole firm: its first price.
2. **The payout.** Part of that cash (75%) is paid out to citizens, per point; the rest is the state's.
3. **Round 2, the worker auction.** A block of every firm (25%) is sold to the firm's own workers for points, at a floor price set by the points the firm's workers hold. Workers may buy more points for cash on an exchange, at round 1's price per point.
4. **The settlement.** Everyone who bought no points gives up the same share of theirs to the buyers, at round 1's price per point.
5. **The fund.** The rest of every firm (45%), and every share round 2 leaves unsold, is held by a fund that all remaining points own.

The simulator builds an artificial economy (people, points, firms, who works where), runs these steps on it, values what everyone ends with at first prices, and scores the outcome against seven objectives: price discovery, a fair share for every citizen, cash for points at fair value, revenue to the state, the workers' claim on their own firm, no concentration of wealth, and nothing to gain from gaming the rules.

## What is here

    main.ipynb              the base case: the design on one economy, part by part
    scenarios.ipynb         the tests: other seeds, settings, rules, people and economies
    sim/                    the design, one module per part, and the charts of main.ipynb
    scenarios/              the code behind scenarios.ipynb
    russia_program/         Russia's voucher program on the same economy, run as a script
    check_run.py            checks a saved run of main.ipynb
    runs/run_01/            the base run: 7 files
    runs/run_01_russia/     the Russia script's run: 11 files
    runs/run_01_scenarios/  the scenarios' run: 2 files

## Running it

Python 3.14 with the packages of `requirements.txt`:

    python3.14 -m venv venv
    venv/bin/pip install -r requirements.txt

Then, in this order, since the second and third step read the base run's settings from `runs/run_01`:

1. Run all cells of `main.ipynb`.
2. `venv/bin/python -m russia_program.run_russia`
3. Run all cells of `scenarios.ipynb`.

Every setting of a run sits in one place: the `params` cell of `main.ipynb`, the `PROGRAM` dict of `russia_program/run_russia.py`, the `scenario_settings` cell of `scenarios.ipynb`. One seed makes every random number, so a run repeats exactly; between machines the last digit of a number can differ.

## Checks

Each run has a check that recomputes it from its saved files and prints one line per check:

    venv/bin/python check_run.py runs/run_01
    venv/bin/python -m russia_program.check_russia runs/run_01_russia
    venv/bin/python -m scenarios.check_scenarios runs/run_01_scenarios

## The runs

- `runs/run_01/`: the people and firms tables with every column of every part, round 1's bids, the run's settings and results, and the curves of the round 2 benchmark and analysis.
- `runs/run_01_russia/`: Russia's program next to the design, with equal points and with the design's points: the comparison, the results, the groups, the variants, the seeds, the people and firms of both worlds, and the printed report.
- `runs/run_01_scenarios/`: one row per scenario, seed and system with its settings and its measures, and the notebook's settings.
