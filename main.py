#!/usr/bin/env python3
"""0/1 knapsack solver: fastest exact method per case.

Reads the batch from /input/<id>.in and writes the answers to
/output/<id>.out. Standard input is closed, standard output is not read.
Standard library only, no network. Python 3.13.

Per case, after dropping items that cannot fit and items worth 0, and
after checking whether everything fits (then the answer is the total
value), the solver picks the cheapest exact method for that case:

  * meet-in-the-middle when n <= 30 and it beats both DPs;
  * DP over capacities when n * W is small;
  * DP over values when n * total value is small;
  * an exact Pareto-frontier DP as a safety net (the rules guarantee
    every case meets one of the four bounds, so this is never needed
    on a valid test, but it keeps the program correct regardless).

Dominated items are NOT pruned: single-item dominance is unsafe for
0/1 knapsack (a dominated item can still belong to the optimum next
to its dominator, e.g. (4,40) and (6,30) with W=10).
"""

import os
from bisect import bisect_right
from itertools import islice, repeat
from operator import add

_INF = 1 << 62
# DP cell budget per case: the rules guarantee n*W <= 2,000,000 or
# n*total_value <= 2,000,000 for the DP kinds, so 2.5M leaves slack
# without ever letting a DP blow up on a huge W or huge values.
_DP_CELLS = 2_500_000


def _dp_weight(items, W):
    """Max value with capacity W; items are (weight, value)."""
    dp = [0] * (W + 1)
    for wi, vi in items:
        # dp[w] = max(dp[w], dp[w - wi] + vi) for w >= wi, computed
        # right-to-left in effect because the shifted source is a
        # snapshot taken before the assignment.
        dp[wi:] = list(map(max, dp[wi:],
                           map(add, islice(dp, W - wi + 1), repeat(vi))))
    return dp[W]


def _dp_value(items, W, total_v):
    """Max value with capacity W via min-weight-per-value DP."""
    dp = [_INF] * (total_v + 1)
    dp[0] = 0
    for wi, vi in items:
        dp[vi:] = list(map(min, dp[vi:],
                           map(add, islice(dp, total_v - vi + 1),
                               repeat(wi))))
    best = 0
    for v, w in enumerate(dp):
        if w <= W:
            best = v
    return best


def _mitm(items, W):
    """Meet in the middle; items are (weight, value), len <= 30."""
    half = len(items) // 2
    left, right = items[:half], items[half:]

    def gen(part):
        res = [(0, 0)]
        for w, v in part:
            res += [(ww + w, vv + v) for ww, vv in res if ww + w <= W]
        return res

    a = gen(left)
    b = gen(right)
    b.sort()
    # Pareto-prune the right half: increasing weight, strictly
    # increasing value, so bisect finds the best partner for any room.
    bw = []
    bv = []
    best = -1
    for w, v in b:
        if v > best:
            best = v
            bw.append(w)
            bv.append(v)
    ans = 0
    for w, v in a:
        i = bisect_right(bw, W - w) - 1
        if i >= 0:
            s = v + bv[i]
            if s > ans:
                ans = s
    return ans


def _frontier(items, W):
    """Exact Pareto-frontier DP; safety net, never expected to run."""
    fr = [(0, 0)]  # (weight, value), sorted, values strictly increasing
    for w, v in items:
        cand = [(ww + w, vv + v) for ww, vv in fr if ww + w <= W]
        if not cand:
            continue
        # Linear merge of two weight-sorted lists, then prune pairs
        # whose value is not above the best value at <= weight.
        new = []
        best = -1
        i = j = 0
        nf, nc = len(fr), len(cand)
        while i < nf or j < nc:
            if j >= nc or (i < nf and fr[i][0] <= cand[j][0]):
                ww, vv = fr[i]
                i += 1
            else:
                ww, vv = cand[j]
                j += 1
            if vv > best:
                best = vv
                new.append((ww, vv))
        fr = new
    return fr[-1][1] if fr else 0


def _solve_case(raw, W):
    """raw: list of (weight, value) for one case."""
    items = []
    sum_w = 0
    sum_v = 0
    for w, v in raw:
        if w <= W and v > 0:
            items.append((w, v))
            sum_w += w
            sum_v += v
    if not items:
        return 0
    if sum_w <= W:
        # Bound (4): every usable item fits.
        return sum_v

    # No dominance pruning: single-item dominance is unsafe for 0/1
    # knapsack (see module docstring).
    n = len(items)
    if n == 1:
        return items[0][1]
    total_v = 0
    for _, v in items:
        total_v += v

    cw = n * W if n * W <= _DP_CELLS else None
    cv = n * total_v if n * total_v <= _DP_CELLS else None
    # Meet in the middle costs about 2**(n/2) subset builds, each
    # heavier than a DP cell, hence the +2 fudge factor.
    cm = (1 << (n // 2 + 2)) if n <= 30 else None

    method = None
    cost = None
    if cw is not None:
        method, cost = "w", cw
    if cv is not None and (cost is None or cv < cost):
        method, cost = "v", cv
    if cm is not None and (cost is None or cm < cost):
        method, cost = "m", cm
    if method == "w":
        return _dp_weight(items, W)
    if method == "v":
        return _dp_value(items, W, total_v)
    if method == "m":
        return _mitm(items, W)
    return _frontier(items, W)


def main():
    # The server mounts the batch at /input and /output; the local
    # process driver instead hands the same directories over as
    # MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR (see the kit's own null
    # entry, which reads them exactly this way).
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(os.listdir(in_dir))
    name = names[0]
    with open(os.path.join(in_dir, name), "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    t = nums[0] if nums else 0
    pos = 1
    out = []
    for _ in range(t):
        n = nums[pos]
        W = nums[pos + 1]
        pos += 2
        raw = []
        for _ in range(n):
            raw.append((nums[pos], nums[pos + 1]))
            pos += 2
        out.append(str(_solve_case(raw, W)))
    stem = name[:-3] if name.endswith(".in") else name
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, stem + ".out"), "wb") as f:
        f.write(("\n".join(out) + "\n").encode())


if __name__ == "__main__":
    main()
