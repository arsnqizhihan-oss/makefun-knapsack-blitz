#!/usr/bin/env python3
"""Exact 0/1 knapsack solver for the make.fun Knapsack Blitz bounty.

Contract: the grader runs `python3 -P -s /bot/main.py` once per test, 1 CPU,
1024 MB. It places the test batch in /input/<id>.in (the only file in /input)
and expects answers in /output/<id>.out. Standard input is closed and
standard output is not read.

Input: first line T (number of cases); per case a line "N W"; then N lines
"weight value". Numbers are decimal integers, no sign or leading zeros,
LF-terminated. Output: T lines, one maximum total value per case, in input
order.

Local testing: MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override the default
/input and /output directories. When the input directory holds no .in files,
the program falls back to a stdin/stdout batch mode (read one batch from
stdin, write answers to stdout).

Method per case (exact; every case in the competition meets at least one of
the four bounds below):
  * drop items with weight > W and items with value 0;
  * if nothing remains -> 0; if everything usable fits -> sum of values;
  * n <= 30                         -> meet-in-the-middle;
  * n * W <= 2,000,000              -> DP over capacities;
  * n * (sum of values) <= 2e6     -> DP over values (min weight per value);
  * otherwise                       -> Pareto-frontier sparse DP (fallback).

Deliberately NOT used: "keep only the max value per weight" and "drop
dominated items" are not exact for 0/1 knapsack (e.g. items (5,10) and (5,9)
with W=10 have optimum 19, but dropping the dominated (5,9) gives 10), so
they are omitted; the exact methods above are fast enough without them.

Standard library only, no network, deterministic: the same input always
produces byte-identical output.
"""

import bisect
import glob
import os
import sys

CAP = 2_000_000


def _dp_capacity(items, W):
    """0/1 knapsack by capacity. Requires W small (n * W bounded).

    Two inner loops, picked by W: a plain backward loop wins when W is
    tiny (per-item slice/list overhead dominates the comprehension), while
    a single list comprehension zipping the shifted slice against dp
    itself wins for larger W (one slice copy instead of two, no
    intermediate shifted list).
    """
    dp = [0] * (W + 1)
    if W <= 256:
        for w, v in items:
            for c in range(W, w - 1, -1):
                nv = dp[c - w] + v
                if nv > dp[c]:
                    dp[c] = nv
    else:
        for w, v in items:
            dp[w:] = [a if a >= b + v else b + v for a, b in zip(dp[w:], dp)]
    return dp[W]


def _dp_value(items, W, total_v):
    """0/1 knapsack by value: dp[x] = min weight achieving value exactly x.

    Same two-loop split as _dp_capacity (plain loop for tiny total_v,
    single comprehension otherwise).
    """
    INF = 1 << 62  # far above any achievable weight sum (<= 2e4 * 1e12)
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    if total_v <= 256:
        for w, v in items:
            for x in range(total_v, v - 1, -1):
                nw = dp[x - v] + w
                if nw < dp[x]:
                    dp[x] = nw
    else:
        for w, v in items:
            dp[v:] = [a if a <= b + w else b + w for a, b in zip(dp[v:], dp)]
    for x in range(total_v, -1, -1):
        if dp[x] <= W:
            return x
    return 0


def _subsets(part, W):
    """All (weight, value) pairs of subsets of part that fit in W."""
    res = [(0, 0)]
    for w, v in part:
        res += [(sw + w, sv + v) for sw, sv in res if sw + w <= W]
    return res


def _mitm(items, W):
    """Meet-in-the-middle, exact for n <= 30."""
    half = len(items) // 2
    right = _subsets(items[half:], W)
    right.sort()
    # Prune right half to strictly increasing values by weight.
    rw = []
    rv = []
    best = -1
    for w, v in right:
        if v > best:
            best = v
            rw.append(w)
            rv.append(v)
    ans = 0
    for w, v in _subsets(items[:half], W):
        i = bisect.bisect_right(rw, W - w) - 1
        if i >= 0:
            tot = v + rv[i]
            if tot > ans:
                ans = tot
    return ans


def _pareto(items, W):
    """Sparse Pareto-frontier DP. Fallback; every competition case meets a
    bound handled above, so this should not trigger on graded tests."""
    frontier = [(0, 0)]  # (weight, value), sorted by weight, values strictly up
    for w, v in items:
        add = [(fw + w, fv + v) for fw, fv in frontier if fw + w <= W]
        merged = sorted(frontier + add)
        pruned = []
        best = -1
        for fw, fv in merged:
            if fv > best:
                best = fv
                pruned.append((fw, fv))
        frontier = pruned
    return frontier[-1][1]


def solve_case(items, W):
    """Maximum total value of a subset of items with total weight <= W."""
    usable = [(w, v) for (w, v) in items if w <= W and v > 0]
    if not usable:
        return 0
    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    n = len(usable)
    cost_cap = n * (W + 1)
    cost_val = n * (total_v + 1)
    if n <= 30:
        # Meet-in-the-middle unless a DP is clearly cheaper.
        mitm_cost = 1 << (n // 2)
        if cost_cap <= CAP and cost_cap < mitm_cost:
            return _dp_capacity(usable, W)
        if cost_val <= CAP and cost_val < mitm_cost:
            return _dp_value(usable, W, total_v)
        return _mitm(usable, W)
    if cost_cap <= cost_val and cost_cap <= CAP:
        return _dp_capacity(usable, W)
    if cost_val <= CAP:
        return _dp_value(usable, W, total_v)
    if cost_cap <= CAP:
        return _dp_capacity(usable, W)
    return _pareto(usable, W)


def solve_stream(data):
    """Parse one whole batch (bytes) and return the list of answers."""
    nums = list(map(int, data.split()))
    if not nums:
        return []
    t = nums[0]
    idx = 1
    out = []
    for _ in range(t):
        n = nums[idx]
        W = nums[idx + 1]
        idx += 2
        items = []
        for _ in range(n):
            items.append((nums[idx], nums[idx + 1]))
            idx += 2
        out.append(solve_case(items, W))
    return out


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    paths = sorted(glob.glob(os.path.join(in_dir, "*.in")))
    if paths:
        os.makedirs(out_dir, exist_ok=True)
        for path in paths:
            name = os.path.splitext(os.path.basename(path))[0]
            with open(path, "rb") as f:
                data = f.read()
            answers = solve_stream(data)
            with open(os.path.join(out_dir, name + ".out"), "w") as f:
                f.write("".join("%d\n" % a for a in answers))
    else:
        data = sys.stdin.buffer.read()
        answers = solve_stream(data)
        sys.stdout.write("".join("%d\n" % a for a in answers))


if __name__ == "__main__":
    main()
