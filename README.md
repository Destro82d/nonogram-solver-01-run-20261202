# nonogram-solver-01-run-20261202

![competition](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)
![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Destro82d/nonogram-solver-01-run-20261202/rank.svg)
![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Destro82d/nonogram-solver-01-run-20261202/reward.svg)

Entry for the make.fun bounty [nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202) (referral code: zg3mv6w3).

## Solver

Exact line solving by block-placement DP (forced cells from the set of placements
consistent with the current cell states), queue propagation to a fixpoint, and
probing — both values of an unknown cell are propagated, contradictions force the
opposite value and cells the two probes agree on are applied. On top of that exact
substrate: belief propagation over the per-line block automata gives cell beliefs;
a min-conflicts/simulated-annealing local search on the sum of per-line mismatch
costs, seeded from the belief sign grid, typically lands within a few mismatches
of a solution; an exact core search then fixes the confident cells and runs
placement-branching search on the uncertain core, widening the core whenever
propagation or search proves a fixing wrong. Belief-guided DFS with decimation
and a plain exact search remain as fallbacks, and a cheapest-placement repair
guarantees a well-formed grid for every instance. All budgets are deterministic
work counts (line solves, BP iterations, local-search steps — the local search
PRNG is seeded by the puzzle text hash), never the clock, so two runs on the
same set produce byte-identical output. Puzzles are solved smallest first under
a shared work pool that bounds the worst-case runtime.

## Practice results

Verified with the kit's local grader (`grade-local --driver process`):
**10/10 puzzles solved, score 1,000,000**, both executions 11.0 s of the 60 s
wall budget, regrade reproduced byte for byte. Per puzzle (size, search nodes,
local time): i001 22×17, 3 nodes, 0.08 s; i002 23×20, 4, 0.07 s; i003 30×24,
2, 0.02 s; i004 26×21, 3, 0.02 s; i005 44×43, 7, 0.66 s; i006 49×40, 7,
0.61 s; i007 61×66, 0 (local search), 0.62 s; i008 60×67, 35, 4.88 s;
i009 65×69, 0 (local search), 1.40 s; i010 65×68, 0 (local search), 1.51 s.
On five synthetic fresh-draw sets built to the generator's tiers and densities,
the solver solved 45 of 50 puzzles (all small and mid puzzles; 19 of 24 in the
60–70 tier).
