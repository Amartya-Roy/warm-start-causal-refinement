#!/bin/sh
# Rerun every synthetic experiment into new_results/. JOBS sets the number of parallel processes.
cd "$(dirname "$0")" || exit 1
export OMP_NUM_THREADS=1
JOBS=${JOBS:-4}
{
for s in code strong; do for i in $(seq 0 49); do echo "five_node $s $i 20"; echo "five_node_untrained $s $i 20"; done; done
for g in Empty GraN-DAG; do for q in uniform untrained ddqn; do
  for p in 10 20 30; do for i in $(seq 0 9); do echo "larger_graphs $p $i $g $q"; echo "no_repeat $p $i $g $q 1"; done; done
  for i in $(seq 10 29); do echo "no_repeat 20 $i $g $q 1"; done
done; done
} | xargs -P "$JOBS" -L 1 sh -c 'e=$1; shift; python "experiments/$e.py" "$@" >/dev/null 2>&1 || echo "FAILED $e $*"' _
python experiments/summarize.py new_results
