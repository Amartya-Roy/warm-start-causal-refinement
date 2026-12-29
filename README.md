# Causal structure refinement with warm-start reinforcement learning

Code and stored runs for the synthetic search experiments in the paper: exact depth on five variables,
larger graphs, and the no-repeat rule.

## Setup

Python 3.10.

    pip install -r requirements.txt

## Print the tables from the stored runs

    python experiments/summarize.py

| Section of the output | Content |
|---|---|
| FIVE VARIABLES | Exact depth and proposals for 50 models in two settings (`code` is the main setting, `strong` has stronger edges) |
| LARGER GRAPHS | Uniform, untrained and DDQN proposals on 10, 20 and 30 variables, without the no-repeat rule |
| NO-REPEAT RULE | The same policies when rejected edits are masked until the graph changes; models 10-29 at p=20 are the confirmation set |

Bootstrap intervals can differ slightly from the paper in the last digits, because they depend on the resampling seed.

## Rerun

    JOBS=8 sh run_all.sh

This writes to `new_results/` and prints the same summary. Single cells:

    python experiments/five_node.py code 0 20
    python experiments/no_repeat.py 20 10 Empty ddqn 1      # last argument: 1 = no-repeat rule on, 0 = off

## Layout

- `warmup/`: Copula-BIC score, edit space, search, exact enumeration and data generator
- `experiments/`: one script per experiment, and the summary
- `protocols/`: the protocol of each experiment, with later additions marked as such
- `results/`: one JSON file per cell, with the proposal count of every seed

The benchmark-network tables in the paper are not covered by this package.

## Contributors

The code was written with Claude Code (Claude, by Anthropic).
