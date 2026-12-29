# Causal structure refinement with warm-start reinforcement learning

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

## Benchmark networks

`benchmark.py` runs our method and the baselines on Sachs, Child, Alarm, Hepar2, DREAM and Andes, and prints one table.

    python benchmark.py --jobs 4                                   # everything, 5 seeds; add --device cuda for a GPU
    python benchmark.py --datasets Child --methods GES WS-GES      # a subset
    python benchmark.py --datasets Child --seeds 1 --budget 2000   # a quick check
    python benchmark.py --summary                                  # table from the finished runs

- Ours: `WS-GD` (GraN-DAG start) and `WS-GES` (GES start), with 100,000 proposals per run. Each seed draws an 80/20 split; the
  initializer and the search use the 80% part, and the 20% part selects the returned graph.
- Baselines: NOTEARS, GOLEM, RL-BIC, ICA-LiNGAM, DirectLiNGAM, PC, CORL, GraN-DAG, GES, GES with Copula-BIC (`GES+C`), and
  hill climbing in Copula-BIC from GES (`WS+HC`). They use `gcastle` 1.0.4 with the settings listed in the paper. KCRL needs TensorFlow 1.13 and runs from
  its authors' repository (https://github.com/UzmaHasan/KCRL).
- Every method gets the same data, metrics and time limit (`--timeout`, 12 hours per run by default). `NC` marks a run that did not finish.
- RL-BIC, CORL, GOLEM and the two largest networks are slow on a CPU.

## Layout

- `benchmark.py`, `data/`: the benchmark runner, and the observations and reference edges of the six networks
- `warmup/`: Copula-BIC score, edit space, search, exact enumeration and data generator
- `experiments/`: one script per experiment, and the summary
- `protocols/`: the protocol of each experiment, with later additions marked as such
- `results/`: one JSON file per cell, with the proposal count of every seed
