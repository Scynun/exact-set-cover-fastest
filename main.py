"""Exact set cover, fastest.

Reads the single /input/<id>.in file (or $MAKEFUN_INPUT_DIR): a batch of
set-cover instances (T, then per instance U M and M subsets), and writes
the minimum number of subsets covering each universe (or -1) to
/output/<id>.out (or $MAKEFUN_OUTPUT_DIR), one integer per line.

Method: subsets are Python-int bitmasks.  Each instance is first reduced
(dominated elements, whose every covering subset also covers another
element, are dropped; elements held by a single subset force that subset
into the cover; dominated subsets are dropped).  Then a preconditioned
primal-dual hybrid gradient run on the fractional packing LP
(maximize sum w_e subject to every subset's weight at most 1) produces
near-optimal dual weights: their sum is a strong lower bound, and the
weight still uncovered bounds every search node.  An iterative-deepening
depth-first search decides coverability with k subsets for
k = lower bound, lower bound + 1, ...: it branches on the uncovered
element held by the fewest subsets, keeps only candidates covering
enough new weight and new elements to meet the bounds, tries them
largest-new-weight first, skips candidates another candidate contains,
and memoizes uncovered masks already shown uncoverable with a budget.
"""

import os
import sys
from math import ceil

sys.setrecursionlimit(10000)


def remap(U, masks, keep_mask):
    """Restrict to elements in keep_mask, renumbered compactly."""
    trans = [-1] * U
    new_u = 0
    x = keep_mask
    while x:
        b = x & -x
        trans[b.bit_length() - 1] = new_u
        new_u += 1
        x ^= b
    out = []
    for m in masks:
        nm = 0
        x = m & keep_mask
        while x:
            b = x & -x
            nm |= 1 << trans[b.bit_length() - 1]
            x ^= b
        if nm:
            out.append(nm)
    return new_u, list(dict.fromkeys(out))


def reduce_instance(U, masks):
    """Return (taken, U, masks) after dominance/essential reductions,
    or None if some element is in no subset."""
    full = (1 << U) - 1
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return None
    taken = 0
    for _ in range(4):
        if U == 0:
            return taken, 0, []
        by_elem = [[] for _ in range(U)]
        for si, m in enumerate(masks):
            x = m
            while x:
                b = x & -x
                by_elem[b.bit_length() - 1].append(si)
                x ^= b
        # Dominated elements: f is dominated if some other element e is
        # held only by subsets that also hold f (covering e covers f).
        # inter[e] = elements common to every subset holding e.
        dom_mask = 0
        inc = [0] * U
        inters = [0] * U
        for e in range(U):
            bits = 0
            inter = full
            for si in by_elem[e]:
                bits |= 1 << si
                inter &= masks[si]
            inc[e] = bits
            inters[e] = inter
        for e in range(U):
            x = inters[e] & ~(1 << e)
            while x:
                b = x & -x
                f = b.bit_length() - 1
                if inc[e] != inc[f] or e < f:
                    dom_mask |= b
                x ^= b
        if dom_mask:
            U, masks = remap(U, masks, full & ~dom_mask)
            full = (1 << U) - 1
            continue
        # Essential subsets: an element held by one subset forces it.
        forced = set()
        for e in range(U):
            if len(by_elem[e]) == 1:
                forced.add(by_elem[e][0])
        if forced:
            covered = 0
            for si in forced:
                covered |= masks[si]
            taken += len(forced)
            rest = [m for si, m in enumerate(masks) if si not in forced]
            U, masks = remap(U, rest, full & ~covered)
            full = (1 << U) - 1
            continue
        # Dominated subsets: a subset contained in another is useless.
        order = sorted(masks, key=lambda m: -m.bit_count())
        kept = []
        kept_by = [[] for _ in range(U)]
        removed = False
        for m in order:
            # A dominator must hold m's rarest element.
            rarest = -1
            rarest_freq = U + len(masks) + 1
            x = m
            while x:
                b = x & -x
                e = b.bit_length() - 1
                if len(by_elem[e]) < rarest_freq:
                    rarest_freq = len(by_elem[e])
                    rarest = e
                x ^= b
            dominated = False
            for k in kept_by[rarest]:
                if m | k == k:
                    dominated = True
                    break
            if dominated:
                removed = True
            else:
                kept.append(m)
                x = m
                while x:
                    b = x & -x
                    kept_by[b.bit_length() - 1].append(m)
                    x ^= b
        masks = kept
        if not removed:
            break
    return taken, U, masks


def solve(U, masks):
    masks = list(dict.fromkeys(m for m in masks if m))
    if not masks:
        return -1
    reduced = reduce_instance(U, masks)
    if reduced is None:
        return -1
    taken, U, masks = reduced
    if U == 0:
        return taken
    full = (1 << U) - 1
    if full in masks:
        return taken + 1

    sets = []
    by = [[] for _ in range(U)]
    bym = [[] for _ in range(U)]
    for si, m in enumerate(masks):
        elems = []
        x = m
        while x:
            b = x & -x
            e = b.bit_length() - 1
            elems.append(e)
            by[e].append(si)
            bym[e].append(m)
            x ^= b
        sets.append(elems)
    M = len(masks)
    sizes = sorted((len(s) for s in sets), reverse=True)
    prefix = [0]
    for s in sizes:
        prefix.append(prefix[-1] + s)
    size_lower = next(k for k in range(len(prefix)) if prefix[k] >= U)

    # Greedy cover (upper bound; also an early exit if it meets the bound).
    uncovered = full
    upper = 0
    while uncovered:
        gains = [(m & uncovered).bit_count() for m in masks]
        uncovered &= ~masks[gains.index(max(gains))]
        upper += 1
    if upper == size_lower:
        return taken + upper

    # Fractional packing weights by preconditioned PDHG on the LP dual.
    iters = 15 if U >= 28 else 10 if U >= 18 else 0
    if iters:
        tau = [0.45 / len(by[e]) for e in range(U)]
        sigma = [3.0 / len(s) for s in sets]
        w = [0.0] * U
        x = [0.0] * M
        wsum = [0.0] * U
        cnt = 0
        half = iters // 2
        for k in range(iters):
            xg = x.__getitem__
            w_new = [max(0.0, wi + ti * (1.0 - sum(map(xg, b))))
                     for wi, ti, b in zip(w, tau, by)]
            wbar = [a + a - b for a, b in zip(w_new, w)]
            wg = wbar.__getitem__
            x = [max(0.0, xi + si * (sum(map(wg, s)) - 1.0))
                 for xi, si, s in zip(x, sigma, sets)]
            w = w_new
            if k >= half:
                wsum = [a + b for a, b in zip(wsum, w)]
                cnt += 1
        w = [a / cnt for a in wsum]
        mx = max(sum(map(w.__getitem__, s)) for s in sets)
        if mx > 1.0:
            w = [a / mx for a in w]
    else:
        # Small instance: scaled 1/(largest subset holding e) weights.
        w = [1.0 / max(len(sets[si]) for si in by[e]) for e in range(U)]
        mx = max(sum(map(w.__getitem__, s)) for s in sets)
        w = [a / mx for a in w]
        x = [0.0] * M
    total_w = sum(w)
    lower = max(ceil(total_w - 1e-9), size_lower)
    if lower >= upper:
        return taken + upper

    # LP-guided greedy: reaching the lower bound settles the instance.
    uncovered = full
    count = 0
    while uncovered and count < lower:
        gains = [(m & uncovered).bit_count() * (0.1 + xi)
                  for m, xi in zip(masks, x)]
        best = max(gains)
        if best <= 0:
            break
        uncovered &= ~masks[gains.index(best)]
        count += 1
    if not uncovered:
        return taken + count

    set_w = {}
    for si, m in enumerate(masks):
        set_w[m] = sum(map(w.__getitem__, sets[si]))
    # Candidates per element as (mask, subset weight) pairs.
    cand_by = [[(m, set_w[m]) for m in bym[e]] for e in range(U)]
    elem_order = sorted(range(U), key=lambda e: len(bym[e]))
    failed = {}

    def dfs(uncovered, k, rem_w, bits,
            cand_by=cand_by, elem_order=elem_order, prefix=prefix,
            w=w, full=full, failed=failed):
        if not uncovered:
            return True
        if k <= 0 or rem_w > k + 1e-9 or bits > prefix[k]:
            return False
        prev = failed.get(uncovered)
        if prev is not None and prev >= k:
            return False
        for e in elem_order:
            if uncovered >> e & 1:
                break
        need_w = rem_w - (k - 1)
        need_bits = bits - prefix[k - 1]
        covered = full ^ uncovered
        cands = []
        for m, sw in cand_by[e]:
            new = m & uncovered
            nb = new.bit_count()
            if nb < need_bits:
                continue
            ov = m & covered
            ow = 0.0
            while ov:
                b = ov & -ov
                ow += w[b.bit_length() - 1]
                ov ^= b
            nw = sw - ow
            if nw >= need_w - 1e-9:
                cands.append((nw, new, nb))
        cands.sort(reverse=True)
        kept = []
        for nw, new, nb in cands:
            for _, other, _ in kept:
                if new | other == other:
                    break
            else:
                kept.append((nw, new, nb))
        for nw, new, nb in kept:
            if dfs(uncovered & ~new, k - 1, rem_w - nw, bits - nb):
                return True
        if prev is None or k > prev:
            failed[uncovered] = k
        return False

    for k in range(lower, upper):
        if dfs(full, k, total_w, U):
            return taken + k
    return taken + upper


def main():
    environ = os.environ
    in_dir = environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(in_dir)[0]
    fd = os.open(in_dir + "/" + name, os.O_RDONLY)
    chunks = []
    while True:
        chunk = os.read(fd, 1048576)
        if not chunk:
            break
        chunks.append(chunk)
    os.close(fd)
    nums = list(map(int, b"".join(chunks).split()))
    pos = 0
    t = nums[pos]
    pos += 1
    answers = []
    for _ in range(t):
        U = nums[pos]
        M = nums[pos + 1]
        pos += 2
        masks = []
        for _ in range(M):
            k = nums[pos]
            pos += 1
            mask = 0
            for _ in range(k):
                mask |= 1 << nums[pos]
                pos += 1
            masks.append(mask)
        answers.append(str(solve(U, masks)))
    out = ("\n".join(answers) + "\n").encode()
    fd = os.open(out_dir + "/" + name[:-3] + ".out",
                 os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o666)
    written = os.write(fd, out)
    while written < len(out):
        written += os.write(fd, out[written:])
    os.close(fd)


main()
