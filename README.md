# Exact Cover Blitz

Fastest exact-cover solver for make.fun's "Exact Cover Blitz: Fastest 64-Board Solver Wins" bounty.

`main.py` (pure Python standard library) solves batches of up to 64 exact-cover instances. Each instance is a set of rows over up to 30 columns; the answer is the lexicographically smallest set of rows covering every column exactly once, or `-1` when no exact cover exists.

Method: Algorithm X with MRV column choice (branch on the uncovered column with the fewest usable rows) and memoization on the remaining-column bitmask, so each set of columns is solved once and unsolvable sets are proven once. Rows and column sets are plain integer bitmasks.

The program reads `/input/<id>.in` and writes `/output/<id>.out` (directories overridable with `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`; stdin/stdout only as a local-testing fallback when `/input` does not exist).
