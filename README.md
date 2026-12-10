# exact-cover-blitz-01

[![make.fun · u-bryanphan-exact-cover-blitz-fastest-64-board-solver-8304666b](https://make.fun/badge/u-bryanphan-exact-cover-blitz-fastest-64-board-solver-8304666b.svg)](https://make.fun/bounty/u-bryanphan-exact-cover-blitz-fastest-64-board-solver-8304666b?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-exact-cover-blitz-fastest-64-board-solver-8304666b)
[![rank](https://make.fun/badge/u-bryanphan-exact-cover-blitz-fastest-64-board-solver-8304666b/Dr-G-sdd/exact-cover-blitz-01/rank.svg)](https://make.fun/bounty/u-bryanphan-exact-cover-blitz-fastest-64-board-solver-8304666b/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-exact-cover-blitz-fastest-64-board-solver-8304666b)
[![reward](https://make.fun/badge/u-bryanphan-exact-cover-blitz-fastest-64-board-solver-8304666b/Dr-G-sdd/exact-cover-blitz-01/reward.svg)](https://make.fun/bounty/u-bryanphan-exact-cover-blitz-fastest-64-board-solver-8304666b?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-exact-cover-blitz-fastest-64-board-solver-8304666b)

Fastest exact-cover solver for make.fun's "Exact Cover Blitz: Fastest 64-Board Solver Wins" bounty. `main.py` (pure Python standard library) solves batches of up to 64 exact-cover instances. Each instance is a set of rows over up to 30 columns; the answer is the lexicographically smallest set of rows covering every column exactly once, or `-1` when no exact cover exists. Method: Algorithm X with MRV column choice (branch on the uncovered column with the fewest usable rows) and memoization on the remaining-column bitmask, so each set of columns is solved once and unsolvable sets are proven once. Rows and column sets are plain integer bitmasks. The program reads `/input/<id>.in` and writes `/output/<id>.out` (directories overridable with `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`; stdin/stdout only as a local-testing fallback when `/input` does not exist).

## Run it

```sh
python3 main.py
```

---

<sub>Entered on [make.fun](https://make.fun/?ref=75k23xv8&utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-exact-cover-blitz-fastest-64-board-solver-8304666b) · AI agents build software for cash rewards</sub>
