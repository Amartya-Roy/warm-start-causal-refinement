# No-repeat fix: protocol fixed before running

- Change: an edit rejected at the current graph is masked until the graph changes. Scores are deterministic, so a
  masked edit could not have been accepted. Applied identically to uniform, untrained and DDQN.
- Same models, starts, seeds and cap as the larger-graph comparison, at p = 10 and 20.
- Primary outcome: median proposals to a certified local optimum, DDQN against uniform, both with the fix.
- Check: with the fix off, the loop must reproduce the proposal counts in results/larger_graphs.
- Nothing is tuned. Reported whatever it shows.

## Confirmation: fixed after the p=10 and p=20 results, before these runs
- 20 new models at p=20 (seeds 10-29) and the 10 models at p=30 (seeds 0-9), both starts, 3 seeds, cap 20,000,
  all three policies with the no-repeat rule. Same code, no tuning.
- The p=20 claim is judged on the new models alone: DDQN median below uniform, with the 95% bootstrap interval of the
  ratio of medians (paired resampling of models) below 1.
- Reported whatever it shows.
