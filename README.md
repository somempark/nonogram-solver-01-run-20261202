# Nonogram Solver — make.fun bounty entry

A nonogram solver written for make.fun's "Build the best nonogram solver,
2 December 2026" bounty ($150 in USDC).

## How it works

`main.ts` (Node 22, no dependencies) reads each puzzle from
`$MAKEFUN_INPUT_DIR/<id>/puzzle.txt` and writes the solved grid to
`$MAKEFUN_OUTPUT_DIR/<id>/solution.txt` (`#` / `.`, one line per row).

The solver combines three exact/approximate techniques:

- **Exact line solving** — a prefix/suffix feasibility DP decides, for
  every row and column, which cells are forced; propagation runs to a
  fixed point.
- **Full probing at shallow depths** — on small puzzles, trying both
  values of an unknown cell and keeping the agreements often finishes
  the puzzle outright.
- **Loopy belief propagation + decimation** — a weighted forward-backward
  line DP (log space) computes per-cell beliefs; messages use cavity
  updates so a factor never counts a cell's own incoming evidence twice.
  The most confident cells are fixed in small batches, then propagation
  re-runs. Branching falls back to the most confident cell first.

Budgets are deterministic work counts (nodes, probes) — never wall-clock
time — so repeated runs produce byte-identical outputs.

## Practice-set result

800,000 / 1,000,000 on the kit's practice set (8 of 10 instances solved;
the two 60–70 puzzles i007/i008 remain unsolved), in ~40 s for the set
(60 s wall budget).

## License

MIT — see `LICENSE`.
