# Exact Cover Blitz — fastest solver for batches of exact-cover instances.
#
# Algorithm X with MRV (always branch on the uncovered column with the
# fewest usable rows) and memoization: solve(mask) returns the
# lexicographically smallest sorted cover of exactly the columns in `mask`
# (or None), and the result for each mask is remembered, so an unsolvable
# set of columns is proven once and never re-searched, and a solvable one
# is never re-solved.  Rows and column sets are plain int bitmasks
# (C <= 30), so all set operations are single integer ops.
#
# Why the memo is sound: which rows may still be used depends only on the
# set of columns still to cover (a row is usable exactly when its mask is
# a subset of the remaining mask), so the best cover of a remaining mask
# does not depend on how the earlier columns were covered.  Merging a
# fixed already-chosen row into a suffix preserves lexicographic order,
# so the smallest cover of a mask is the smallest, over the rows covering
# the MRV column, of the chosen row merged with the best cover of the
# mask that row leaves behind.  No cover is ever enumerated in full:
# the search only ever keeps the best cover found for each mask.
#
# I/O: the grader mounts one test case at /input/<id>.in and expects the
# answers at /output/<id>.out (directories passed as MAKEFUN_INPUT_DIR /
# MAKEFUN_OUTPUT_DIR, defaulting to /input and /output).  Standard input
# is closed and standard output is not read in grading, so the file mode
# is the real path; stdin/stdout is only a fallback for local testing
# when /input does not exist.
import os
import sys
from functools import lru_cache


def solve_instance(R, C, row_masks):
    """Return the lexicographically smallest sorted tuple of row indices
    covering columns 0..C-1 exactly once, or None if there is no cover."""
    full = (1 << C) - 1

    # col_rows[c] = row indices covering column c.
    col_rows = [[] for _ in range(C)]
    for i, m in enumerate(row_masks):
        mm = m
        while mm:
            b = mm & -mm
            col_rows[b.bit_length() - 1].append(i)
            mm ^= b
    # A column no row covers makes the instance unsolvable at once.
    for c in range(C):
        if not col_rows[c]:
            return None

    masks = tuple(row_masks)
    cols = tuple(tuple(v) for v in col_rows)

    @lru_cache(maxsize=None)
    def solve(mask):
        if mask == 0:
            return ()
        # MRV: the uncovered column with the fewest usable rows.  Count
        # first (no list built per column) and materialise the candidate
        # list only for the winning column; ~mask is hoisted out of the
        # per-row test.
        not_mask = ~mask
        best_col = -1
        best_n = 0
        m = mask
        while m:
            b = m & -m
            c = b.bit_length() - 1
            n = 0
            for r in cols[c]:
                if masks[r] & not_mask == 0:
                    n += 1
            if n == 0:
                return None
            if best_col < 0 or n < best_n:
                best_col = c
                best_n = n
                if n == 1:
                    break
            m ^= b
        best_rows = [r for r in cols[best_col] if masks[r] & not_mask == 0]
        best = None
        for r in best_rows:
            sub = solve(mask ^ masks[r])
            if sub is not None:
                cand = tuple(sorted((r,) + sub))
                if best is None or cand < best:
                    best = cand
        return best

    return solve(full)


def parse_and_solve(data):
    """Parse the whole batch (bytes) and return the answer lines."""
    lines = data.split(b"\n")
    # Drop a trailing empty piece from a final newline; interior lines
    # are never empty in the graded format.
    if lines and lines[-1] == b"":
        lines.pop()
    t = int(lines[0])
    pos = 1
    out = []
    for _ in range(t):
        r_c = lines[pos].split()
        pos += 1
        R = int(r_c[0])
        C = int(r_c[1])
        row_masks = []
        for _ in range(R):
            m = 0
            for tok in lines[pos].split():
                m |= 1 << int(tok)
            pos += 1
            row_masks.append(m)
        cover = solve_instance(R, C, row_masks)
        if cover is None:
            out.append("-1")
        else:
            out.append(" ".join(str(i) for i in cover))
    return out


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if os.path.isdir(in_dir):
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
        for name in names:
            with open(os.path.join(in_dir, name), "rb") as f:
                data = f.read()
            answers = parse_and_solve(data)
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as f:
                f.write("\n".join(answers) + "\n")
    else:
        # Local-testing fallback only: the grader never takes this path.
        answers = parse_and_solve(sys.stdin.buffer.read())
        sys.stdout.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
