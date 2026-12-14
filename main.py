# Exact Cover Blitz — fastest solver for batches of exact-cover instances.
#
# Algorithm X with MRV (branch on the uncovered column with the fewest
# usable rows), forced-row propagation, and memoization:
# solve(mask, usable) returns the lexicographically smallest exact
# cover of exactly the columns in `mask`, and the result for each mask
# is remembered, so an unsolvable set of columns is proven once and
# never re-searched, and a solvable one is never re-solved.  No cover
# is ever enumerated in full: the search only keeps the best cover
# found for each mask, which is what makes instances with billions of
# covers tractable.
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
# instead of a Python loop over the column's rows.
#
# Forced-row propagation: the MRV scan goes in plain column order and
# stops early on a dead column (count 0) or a forced column (count
# 1).  A forced column's only row is in every cover, so instead of
# branching on it and paying a recursive call (plus a fresh scan) per
# forced row, solve() applies it on the spot — updating mask, usable
# and the accumulated `forced` encoding — and rescans, until no
# column is forced or a dead column proves the mask unsolvable.
# Propagation is deterministic, so the optimum for the original mask
# is `forced` OR the optimum of the propagated mask, and that merged
# value is what is stored in the memo under the original mask (the
# -1 sentinel needs no special case: -1 | forced == -1); the
# propagated mask itself is stored too, so reaching it directly from
# another branch does not re-run the branching level below it.  If
# propagation reaches a mask already in the memo, its stored optimum
# is merged the same way.  Comparing sub-covers of the propagated
# mask without `forced` is sound for the pruning below: forced rows
# are disjoint from every usable row, so OR-ing the same `forced`
# into both sides never changes which of two sub-covers is larger.
#
# Branching column: plain MRV, with one lexicographic tie-break —
# among columns tied at the minimum count, a column whose usable set
# is numerically larger (contains smaller rows) replaces the current
# choice, but only if it contains one of the six smallest rows
# (bits >= 1 << 58, i.e. some row <= 5).  Deciding early whether a
# very small row is in the cover makes the bound pruning below fire
# much sooner.  The restriction to very small rows matters:
# overriding column order on every tie (or reordering columns by
# degree) measurably enlarged the search tree on tiling instances,
# where column order carries spatial locality, while the restricted
# version keeps the gain on mixed instances and does not hurt
# tilings.
#
# Candidate order and pruning: candidates are tried in decreasing
# order of their upper bound child_usable | bit (see below), so a
# strong `best` is usually found first and the remaining candidates
# prune earlier; with two candidates this is a single compare, with
# more it is a sort of the (few) candidates.  Once a cover `best` is
# known, a candidate row r can only beat it if bit(r) | sub > best,
# where sub is a cover of the child mask built from rows in the
# child's usable set, so sub <= child_usable as integers (a subset
# of bits is never numerically larger).  Hence if
# child_usable | bit(r) <= best the candidate cannot win and its
# subcall is skipped — with candidates in bound order, every later
# candidate is skipped too.  This fires often once `best` contains a
# small row that conflicts with r, and is a single OR and compare.
#
# The two lexicographic heuristics (tie-break and bound order) are
# enabled only when the average column degree (total size of the
# deduplicated rows / C) is at most 8.  On denser instances MRV counts are large, bounds
# rarely prune, and the heuristics measurably slow the search down;
# there the solver falls back to plain column-order MRV with
# smallest-row-first candidates.  Forced propagation and memoization
# are always on.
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
# _BIT_BY_BL[bl] is the single-bit int with bit_length bl (index 0 is
# a dummy), so the candidate loops recover a row's bit from its
# bit_length with one tuple lookup instead of a shift.
_BIT_BY_BL = (0,) + tuple(1 << i for i in range(64))
# Column token -> column bit, so parsing a row is one dict lookup per
# token instead of an int() call plus a tuple index (measurably
# faster on the ~10k tokens of a full batch).  Non-canonical tokens
# (e.g. with leading zeros) miss the dict and fall back to int().
_TOK_BIT = {str(i).encode(): 1 << i for i in range(30)}


def solve_instance(R, C, row_masks):
    """Return the lexicographically smallest exact cover of columns
    0..C-1 encoded as reversed row bits (row i = bit 63-i), or -1 if
    there is no cover."""
    # Deduplicate rows (smallest index wins) and build col_rows,
    # indexed by the bit_length of the column bit (column c at index
    # c + 1, so the scan needs no -1 adjustment; index 0 is a dummy
    # nonzero entry so the uncovered-column check below stays a
    # plain `0 in col_rows`).  col_rows[c + 1] is the bitset of
    # surviving rows covering column c.
    seen = set()
    rows = []
    col_rows = [1] + [0] * C
    all_bits = 0
    total_size = 0
    for i, m in enumerate(row_masks):
        if m in seen:
            continue
        seen.add(m)
        rows.append((i, m))
        total_size += m.bit_count()
        bit = 1 << (63 - i)
        all_bits |= bit
        while m:
            b = m & -m
            col_rows[b.bit_length()] |= bit
            m ^= b
    # A column no row covers makes the instance unsolvable at once.
    if 0 in col_rows:
        return -1
    # Lexicographic heuristics pay off only at moderate column
    # degree; see the header comment.
    lex = total_size <= 8 * C

    # row_info, indexed by the bit_length of the row bit (row i at
    # index 64 - i, so the candidate loop recovers it directly from
    # the bit): (row mask, bitset of rows covering none of the row's
    # columns) for surviving rows.
    row_info = [None] * 65
    for i, rm in rows:
        conflict = 0
        m = rm
        while m:
            b = m & -m
            conflict |= col_rows[b.bit_length()]
            m ^= b
        row_info[64 - i] = (rm, all_bits ^ conflict)

    memo = {0: 0}
    col_rows = tuple(col_rows)
    row_info = tuple(row_info)

    # Hot loop: closure values are bound as default arguments (fast
    # local lookups); `rec` and `memo_get` are patched below.
    def solve(mask, usable, col_rows=col_rows, row_info=row_info,
              memo=memo, rec=None, bit_count=int.bit_count,
              bit_length=int.bit_length, bit_by_bl=_BIT_BY_BL,
              memo_get=None, lex=lex):
        hit = memo_get(mask)
        if hit is not None:
            return hit
        orig_mask = mask
        forced = 0
        # Forced-row propagation: rescan after each forced row until
        # the MRV scan completes with no forced (or dead) column.
        # best_bits/best_n from the final scan are the branching
        # column and its candidate count (always >= 2 here).
        while True:
            best_n = 65
            best_bits = 0
            forced_bit = 0
            m = mask
            while m:
                b = m & -m
                m ^= b
                bits = col_rows[bit_length(b)] & usable
                n = bit_count(bits)
                if n < best_n:
                    if n == 0:
                        memo[orig_mask] = -1
                        if forced:
                            memo[mask] = -1
                        return -1
                    best_n = n
                    best_bits = bits
                    if n == 1:
                        forced_bit = bits
                        break
                elif lex and n == best_n and bits > best_bits \
                        and bits >= 1 << 58:
                    # Tie-break towards a column containing one of
                    # the six smallest rows (row <= 5 has bit
                    # >= 1 << 58); see the header comment.
                    best_bits = bits
            if not forced_bit:
                break
            rm, keep = row_info[bit_length(forced_bit)]
            mask ^= rm
            usable &= keep
            forced |= forced_bit
            if not mask:
                memo[orig_mask] = forced
                return forced
            hit = memo_get(mask)
            if hit is not None:
                # Merge the forced rows into the stored optimum
                # (-1 | forced == -1 covers the unsolvable case).
                res = hit | forced
                memo[orig_mask] = res
                return res
        # Branch on the MRV column's usable rows, keeping the
        # largest encoding.  With the lexicographic heuristics on,
        # candidates go in decreasing upper-bound order so `best`
        # grows early and the bound check below can stop the loop;
        # otherwise smallest row first (highest reversed bit first).
        best = -1
        bits = best_bits
        if lex and best_n > 2:
            cands = []
            while bits:
                bl = bit_length(bits)
                bit = bit_by_bl[bl]
                bits ^= bit
                rm, keep = row_info[bl]
                child_usable = usable & keep
                cands.append((child_usable | bit, bit, rm,
                              child_usable))
            cands.sort(reverse=True)
            for bound, bit, rm, child_usable in cands:
                if bound <= best:
                    break
                # If the subcall fails, sub is -1 and -1 | bit ==
                # -1, which never beats best (>= -1); so the
                # sentinel needs no separate check before merging.
                cand = rec(mask ^ rm, child_usable) | bit
                if cand > best:
                    best = cand
        elif lex and best_n == 2:
            # Two candidates: one bound compare instead of a sort.
            bl = bit_length(bits)
            bit1 = bit_by_bl[bl]
            rm1, keep1 = row_info[bl]
            child1 = usable & keep1
            bound1 = child1 | bit1
            bl = bit_length(bits ^ bit1)
            bit2 = bit_by_bl[bl]
            rm2, keep2 = row_info[bl]
            child2 = usable & keep2
            bound2 = child2 | bit2
            if bound2 > bound1:
                bit1, rm1, child1, bound1, bit2, rm2, child2, bound2 = \
                    bit2, rm2, child2, bound2, bit1, rm1, child1, bound1
            best = rec(mask ^ rm1, child1) | bit1
            if bound2 > best:
                cand = rec(mask ^ rm2, child2) | bit2
                if cand > best:
                    best = cand
        else:
            while bits:
                bl = bit_length(bits)
                bit = bit_by_bl[bl]
                bits ^= bit
                rm, keep = row_info[bl]
                child_usable = usable & keep
                # Upper-bound pruning: this candidate's cover is at
                # most child_usable | bit, so it cannot beat `best`
                # if that bound does not exceed it.  No `best >= 0`
                # guard is needed: the bound is >= bit >= 1 > -1, so
                # nothing is pruned while best is still -1.
                if child_usable | bit <= best:
                    continue
                cand = rec(mask ^ rm, child_usable) | bit
                if cand > best:
                    best = cand
        # Merge the forced rows back in (best == -1 stays -1), and
        # memoize the propagated mask as well as the original.
        res = best | forced
        memo[orig_mask] = res
        if forced:
            memo[mask] = best
        return res

    solve.__defaults__ = (col_rows, row_info, memo, solve,
                          int.bit_count, int.bit_length, _BIT_BY_BL,
                          memo.get, lex)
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
