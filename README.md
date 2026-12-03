![](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)
![](https://make.fun/badge/nonogram-solver-01-run-20261202/belski21-growl/makefun-nonogram-solver-01-run-20261202-v2/rank.svg)
![](https://make.fun/badge/nonogram-solver-01-run-20261202/belski21-growl/makefun-nonogram-solver-01-run-20261202-v2/reward.svg)
https://make.fun/bounty/nonogram-solver-01-run-20261202

# Nonogram solver v2

One program (`main.ts`, Node 22, stdlib only) that answers all 10 instances
of a set in a single run: it reads `/input/<id>/puzzle.txt` and writes
`/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row).

Method: exact line solving (forward/backward DP over block placements)
propagated to a fixed point, then loopy belief propagation over the
row/column factor graph (cavity marginals from a weighted line DP,
damping 0.5), agreement decimation in small batches with shrink-and-ban
backtracking, a BP-guided DFS over the remaining core when confidence
drops, and a min-conflicts repair from the BP-rounded grid as a last
phase. All budgets are counted in work (line solves / BP passes /
search nodes / repair steps), never in wall-clock time, so two
executions on the same set write byte-identical output.

Practice set score: 900,000 / 1,000,000 (9 of 10 solved; only i008
resists). Fresh sets drawn with the kit generator: 900,000 / 1,000,000 /
1,000,000. Total wall on the practice set: ~20 s of the 60 s budget
(grade-local: executions 19.8 s / 19.9 s, reproduced byte for byte).
Size (grader): 33,684 bytes over 4 files — far above the 734-byte
practice prize cutoff, so this entry competes on score, not on size.
See `build-log.md` for the experiments, the per-instance numbers, and
the honest rank estimate.
