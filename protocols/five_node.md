# Five-variable rerun: protocol fixed before running

- 50 linear SEMs (seeds 0-49), p=5, n=1,000, random order DAG with edge probability .5.
- Main setting "code": weights from `warmup.synthetic.linear_sem` (|w| in [.2,.5], divided by sqrt(in-degree)).
- Sensitivity setting "strong": |w| in [.5,2], random sign, unit noise. Reported whatever it shows.
- Score: training Copula-BIC from `warmup.scoring`, rounded to 1e-6 so score-equivalent graphs tie exactly.
- Edits: add/delete/reverse, no in-degree cap. Exact depth: longest strictly improving path over all 29,281 DAGs.
- Starts: empty, PC, GES, GraN-DAG (gcastle, settings of the baseline table; undirected edges oriented
  to stay acyclic, lower index first).
- Policies: `run_search` with method rp (uniform) and ddqn, paper defaults, cap 100,000 proposals,
  stop at the first certified 1-optimum. 20 seeds per instance, start and policy.
- Primary outcome: median proposals to a local optimum, pooled over instances and seeds, with a
  95% bootstrap interval resampling instances. Failures to hit within the cap count as the cap.
- Secondary: mean exact depth, reachable starts, mean insertion path length.
- Certification scans, initializer fitting and policy updates are excluded from the counts.

## Added after seeing the main results (exploratory)
- "frozen": the same epsilon-greedy DDQN policy with network updates switched off, same seeds, to separate the
  cost of the epsilon-greedy rule from the effect of learning.
