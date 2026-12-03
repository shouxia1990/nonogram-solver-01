# Nonogram Solver

A nonogram (paint-by-numbers) solver written for make.fun's
"Build the best nonogram solver, 2 December 2026" bounty.

`main.ts` (Node 22, no dependencies) reads every puzzle under
`/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt`
(`#` filled, `.` empty). It combines exact line solving
(forward/backward dynamic programming over each line's placements),
full cell probing at every search node, and depth-first search that
branches on the first unknown cell of the most constrained line.
All limits are counts of line solves, never the wall clock, so two
runs on the same set write identical bytes.

Local practice score (official kit, process driver): 600,000 / 1,000,000
(6 of 10 practice puzzles solved, all 10 answered in format).
