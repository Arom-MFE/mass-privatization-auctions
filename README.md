# Auction Design for Mass Privatization

Replication code and saved results for the paper

> Alexander Rom. *Auction Design for Mass Privatization: Pricing Firms and Allocating Ownership.* 2026.

## Overview

The paper proposes a two-round auction mechanism for mass privatization, the transfer of a country's state firms to citizens who hold vouchers but almost no cash. Investors first bid cash for a block of every firm in an ascending clock auction, so every firm has a price before any voucher is spent, and citizens receive most of that cash. The insiders of each firm, its managers and workers, then bid vouchers for a block of their own firm in a proportional auction with a price floor. A fund holds the remaining shares for all citizens.

This repository contains the simulator behind the paper. It builds an artificial economy of citizens, vouchers, firms and investors, carries out the whole sale step by step, and measures what every group ends with. It also runs the Russian voucher system of 1992 to 1994, rebuilt from its rules, on the same economy, and scores both systems on the paper's seven objectives.

The repository serves two purposes:

- **Replication.** Every number in the paper's tables and figures can be recomputed from the code and the saved runs.
- **New experiments.** Nothing is tied to the paper's economy. The population, the firms, the investors, the sizes of the design and the behavior of bidders are all settings, so the mechanism can be run on any other economy.

## Repository structure

```
main.ipynb                 the base economy: the mechanism run step by step on one draw
scenarios.ipynb            robustness: the base economy with one setting changed at a time
sim/                       the simulator, one module per step of the sale
    world.py                   citizens, their points, firms and who works where
    cash_auction.py            round 1, the ascending clock auction
    payout.py                  the payout of round 1's cash
    exchange.py                the lock, the exchange and the settlement
    worker_auction.py          round 2, the proportional auction with a floor
    worker_equilibrium.py      round 2 against its equilibrium
    sizes.py                   the deal, the no-gift block, the floor benchmark, the frontier
    outcomes.py                final holdings and the measures of the objectives
    files.py                   reading and writing a run
    streams.py                 the random streams of a run
    plots.py                   the charts of main.ipynb
scenarios/                 the code behind scenarios.ipynb
russia_program/            the rebuilt Russian system, run as a script
check_run.py               verification of a saved run of main.ipynb
runs/                      the saved runs behind the paper
requirements.txt           pinned package versions
```

## Installation

The code runs on Python 3.14 with NumPy, pandas, Matplotlib and Jupyter, at the versions pinned in `requirements.txt`.

```
python3.14 -m venv venv
venv/bin/pip install -r requirements.txt
```

## Reproducing the paper

Run the three steps in this order. The second and the third read the settings of the base economy from `runs/run_01`.

| Step | How to run | Writes | Results in the paper |
|---|---|---|---|
| 1. Base economy | all cells of `main.ipynb` | `runs/run_01` | Sections 5.1 to 5.5, Tables 2 and 3, Figures 3 to 5 |
| 2. Russian system | `venv/bin/python -m russia_program.run_russia` | `runs/run_01_russia` | Sections 5.6 and 5.7, Table 4, Tables B3 and C1 |
| 3. Robustness | all cells of `scenarios.ipynb` | `runs/run_01_scenarios` | Section 6, Tables B1 and B2, Figures 6 and 7 |

A run is fixed by its settings and its seed, from which every random number is made, so it repeats exactly. Between machines the last digit of a number can differ. The base economy of the paper is seed 42, and the twenty draws of the robustness section are seeds 1 to 20.

The saved runs are CSV files:

- `runs/run_01`: the citizens and firms with every column of every step, the bids of round 1, the settings and results of the run, and the equilibrium curves of round 2.
- `runs/run_01_russia`: the Russian system next to the design, with equal points and with the points of the base economy, its variants, its twenty draws and a printed report.
- `runs/run_01_scenarios`: one row per case, draw and system, with its settings and all its measures.

## Running other economies

Every setting of a run sits in the `params` cell of `main.ipynb`. Vouchers are counted in points, as in the paper.

| Setting | Meaning | Paper | Base value |
|---|---|---|---|
| `seed` | the random draw | | 42 |
| `n_people`, `n_firms` | citizens and firms | $N$, $J$ | 100,000 and 20 |
| `avg_points`, `sigma_points` | mean and spread of points per citizen | $\sigma_B$ | 100 and 0.5 |
| `insider_share` | share of citizens who are insiders | $\iota$ | 0.2 |
| `sigma_headcount`, `min_headcount` | spread of firm sizes, smallest firm | $\sigma_L$ | 0.8 and 100 |
| `avg_book_per_worker`, `sigma_book` | book value per insider and its spread | $\kappa$, $\sigma_K$ | 1,000 and 0.3 |
| `min_investors`, `avg_investors` | fewest and average investors per firm | $\underline{n}$, $\bar n$ | 2 and 4 |
| `sigma_investor` | spread of investors' values | $\sigma_v$ | 0.5 |
| `cash_block`, `worker_block`, `fund_block` | the three blocks of every firm | $a$, $w$, $s$ | 0.30, 0.25, 0.45 |
| `locked_share` | the lock | $\phi$ | 0.20 |
| `payout_share` | share of round 1's cash paid to citizens | $1 - \tau$ | 0.75 |
| `join_chance` | turnout of insiders in round 2 | $\eta$ | 0.8 |
| `sigma_worker` | spread of insiders' valuations | $\sigma_\theta$ | 0.3 |
| `cash_value` | value of cash to a citizen | $\lambda$ | 1.5 |
| `exchange_round2` | whether insiders can buy points | | `True` |

The blocks must add up to one, and the lock cannot exceed the fund block; the notebook stops with a message otherwise. `public_block` stays at 0: it belongs to the third round that the paper drops in Section 7.2. A few names in the code differ from the paper's terms: `worker` stands for an insider, `first_price` for the cash price, a seed for a draw and a scenario for a case.

To keep the paper's runs, give a new economy its own run number:

1. In `main.ipynb`, change `params` and set `run_number = 2`. The run is written to `runs/run_02`.
2. In `russia_program/run_russia.py`, set `design_run_number` and `run_number` in the `PROGRAM` dict to 2. The same dict holds the rules of the Russian system, such as the sizes of its blocks and the share of vouchers that are sold.
3. In `scenarios.ipynb`, set `base_run_number` and `run_number` in the `scenario_settings` cell to 2. The lists in that cell say which values each setting takes, and `n_seeds` on how many draws each case is run.

## Verification

Each run has a script that computes it again from its own saved files, compares the two step by step and prints one line per check. The scripts change nothing and work on any run folder.

```
venv/bin/python check_run.py runs/run_01
venv/bin/python -m russia_program.check_russia runs/run_01_russia
venv/bin/python -m scenarios.check_scenarios runs/run_01_scenarios
```

The saved runs pass all 53, 40 and 9 checks.

## Citation

```bibtex
@misc{rom2026auction,
  author       = {Rom, Alexander},
  title        = {Auction Design for Mass Privatization: Pricing Firms and Allocating Ownership},
  year         = {2026},
  howpublished = {\url{https://github.com/Arom-MFE/mass-privatization-auctions}}
}
```

## License

The code is released under the MIT License; see `LICENSE`.