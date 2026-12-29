# Larger-graph comparison: protocol fixed before running

- p in {10, 20, 30}; 10 linear SEMs per p (seeds 0-9), expected 1.5p edges, weights and noise of the main
  five-variable setting, n=1,000. Starts: empty graph and GraN-DAG.
- Policies: uniform, DDQN (paper defaults), DDQN with updates off ("untrained"). 3 seeds each.
- Stop at the first certified local optimum; cap 20,000 proposals. A run that misses counts as the cap in the median.
- Primary outcome: median proposals, by p, start and policy. Also reported: hits, and the share of
  proposals that improve the score. Reported whatever it shows.
