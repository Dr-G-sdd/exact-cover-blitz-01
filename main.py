# Exact Cover Blitz — fastest solver for batches of exact-cover instances.
#
# Algorithm X with MRV (branch on the uncovered column with the fewest
# usable rows) and memoization: solve(mask, usable) returns the
# lexicographically smallest exact cover of exactly the columns in
# `mask`, and the result for each mask is remembered, so an unsolvable
# set of columns is proven once and never re-searched, and a solvable
# one is never re-solved.  No cover is ever enumerated in full: the
# search only keeps the best cover found for each mask, which is what
# makes instances with billions of covers tractable.
#
# Cover representation: row i is encoded as bit (63 - i) of a plain
# int, and a cover is the OR of its rows' bits.  Two distinct exact
# covers of the same columns are never in a subset relation (rows are
# non-empty and column-disjoint within a cover), so their
# lexicographic order is decided by the smallest row in their
# symmetric difference: the cover containing it is smaller.  Under the
# reversed-bit encoding that row is the highest differing bit, so the
# lexicographically smallest cover is exactly the numerically largest
# encoded cover.  Merging a chosen row into a sub-cover is one OR and
# comparing candidates is one integer compare; -1 is the "no cover"
# sentinel (real covers are >= 0, and the empty cover of mask 0 is 0).
#
# Usable-row bitsets: `usable` is the set of rows (same reversed-bit
# encoding) whose column mask is a subset of `mask` — exactly the
# rows that may still be chosen.  It is a function of `mask` alone,
# so memoizing on `mask` is sound.  Choosing row r leaves
# mask ^ row_mask[r], and the rows usable there are the currently
# usable rows covering no column of r, i.e. usable & keep[r] with
# keep[r] precomputed as the complement of the union of the row-sets
# of r's columns.  So `usable` is maintained incrementally with one
# AND per candidate, and the MRV scan counts a column's usable rows
# as (col_rows[c] & usable).bit_count() — C-speed bit operations
# instead of a Python loop over the column's rows.  The scan goes in
# plain column order (the tie-breaking this gives matters: reordering
# columns by degree measurably enlarged the search tree on tiling
# instances) and stops early on a dead column (count 0) or a forced
# column (count 1); branching on a forced column is sound even
# without checking the remaining columns, as any dead end there is
# found in the subcall.
#
# Candidate pruning: candidates are tried smallest row first.  Once a
# cover `best` is known, a candidate row r can only beat it if
# bit(r) | sub > best, where sub is a cover of the child mask built
# from rows in the child's usable set, so sub <= child_usable as
# integers (a subset of bits is never numerically larger).  Hence if
# child_usable | bit(r) <= best the candidate cannot win and its
# subcall is skipped.  This fires often once `best` contains a small
# row that conflicts with r, and is a single OR and compare.
#
# Setup reduction: duplicate rows keep only their smallest index (a
# cover using a larger duplicate could swap in the smaller one and
# become lexicographically smaller, so the larger never appears in
# the answer).
#
# Parsing stays line-based: rows have variable length with no count
# prefix, so line boundaries are part of the format and a flat token
# stream would lose them.
#
# I/O: the grader mounts one test case at /input/<id>.in and expects
# the answers at /output/<id>.out (directories passed as
# MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR, defaulting to /input and
# /output).  Standard input is closed and standard output is not read
# in grading, so the file mode is the real path; stdin/stdout is only
# a fallback for local testing when /input does not exist.
import os
import sys

_POW2 = tuple(1 << i for i in range(30))
# Column token -> column bit, so parsing a row is one dict lookup per
# token instead of an int() call plus a tuple index (measurably
# faster on the ~10k tokens of a full batch).  Non-canonical tokens
# (e.g. with leading zeros) miss the dict and fall back to int().
_TOK_BIT = {str(i).encode(): 1 << i for i in range(30)}


def solve_instance(R, C, row_masks):
    """Return the lexicographically smallest exact cover of columns
    0..C-1 encoded as reversed row bits (row i = bit 63-i), or -1 if
    there is no cover."""
    # Deduplicate rows (smallest index wins) and build col_rows[c],
    # the bitset of surviving rows covering column c.
    seen = set()
    rows = []
    col_rows = [0] * C
    all_bits = 0
    for i, m in enumerate(row_masks):
        if m in seen:
            continue
        seen.add(m)
        rows.append((i, m))
        bit = 1 << (63 - i)
        all_bits |= bit
        while m:
            b = m & -m
            col_rows[b.bit_length() - 1] |= bit
            m ^= b
    # A column no row covers makes the instance unsolvable at once.
    if 0 in col_rows:
        return -1

    # row_info[i] = (row mask, bitset of rows covering none of row
    # i's columns) for surviving rows, indexed by original row number
    # so the candidate loop can recover it from the row bit: bit
    # position p = 63 - i and bit_length = p + 1, so i = 64 -
    # bit_length.
    row_info = [None] * 64
    for i, rm in rows:
        conflict = 0
        m = rm
        while m:
            b = m & -m
            conflict |= col_rows[b.bit_length() - 1]
            m ^= b
        row_info[i] = (rm, all_bits ^ conflict)

    memo = {0: 0}

    # Hot loop: closure values are bound as default arguments (fast
    # local lookups); `rec` is patched to the function itself below.
    def solve(mask, usable, col_rows=tuple(col_rows),
              row_info=tuple(row_info), memo=memo, rec=None):
        hit = memo.get(mask)
        if hit is not None:
            return hit
        # MRV scan over uncovered columns, in column order.
        best_n = 65
        best_bits = 0
        m = mask
        while m:
            b = m & -m
            m ^= b
            bits = col_rows[b.bit_length() - 1] & usable
            n = bits.bit_count()
            if n < best_n:
                if n == 0:
                    memo[mask] = -1
                    return -1
                best_n = n
                best_bits = bits
                if n == 1:
                    break
        # Try the branching column's usable rows, smallest row first
        # (highest reversed bit first), keeping the largest encoding.
        best = -1
        bits = best_bits
        while bits:
            bl = bits.bit_length()
            bit = 1 << (bl - 1)
            bits ^= bit
            rm, keep = row_info[64 - bl]
            child_usable = usable & keep
            # Upper-bound pruning: this candidate's cover is at most
            # child_usable | bit, so it cannot beat `best` if that
            # bound does not exceed it.  No `best >= 0` guard is
            # needed: the bound is >= bit >= 1 > -1, so nothing is
            # pruned while best is still the -1 sentinel.
            if child_usable | bit <= best:
                continue
            # If the subcall fails, sub is -1 and -1 | bit == -1,
            # which never beats best (>= -1); so the sentinel needs
            # no separate check before merging the row bit.
            cand = rec(mask ^ rm, child_usable) | bit
            if cand > best:
                best = cand
        memo[mask] = best
        return best

    solve.__defaults__ = (tuple(col_rows), tuple(row_info), memo, solve)
    return solve((1 << C) - 1, all_bits)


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
    pow2 = _POW2
    tok_bit = _TOK_BIT
    for _ in range(t):
        r_c = lines[pos].split()
        pos += 1
        R = int(r_c[0])
        C = int(r_c[1])
        row_masks = []
        append = row_masks.append
        for _ in range(R):
            m = 0
            for tok in lines[pos].split():
                try:
                    m |= tok_bit[tok]
                except KeyError:
                    m |= pow2[int(tok)]
            pos += 1
            append(m)
        cover = solve_instance(R, C, row_masks)
        if cover < 0:
            out.append("-1")
        else:
            # Extract row indices in ascending order: highest set bit
            # first is the smallest row index.
            idx = []
            while cover:
                bl = cover.bit_length()
                idx.append(str(64 - bl))
                cover ^= 1 << (bl - 1)
            out.append(" ".join(idx))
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
