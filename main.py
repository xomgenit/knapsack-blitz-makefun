# Exact 0/1 knapsack batch solver.
# Per case it picks the cheapest exact method for the case's shape:
#   all usable items fit -> sum of values
#   SWAR-packed DP over capacities (many capacities per big-int lane block)
#   SWAR-packed DP over values (min weight per value)
#   meet in the middle (few usable items)
# Reads the only file in /input, writes answers to /output/<id>.out.
import os

# cache: (W, L) -> (repunit, high-bit mask, all-lanes mask, {w: keep-mask})
_cap_cache = {}
# cache: (V, L) -> (repunit, high-bit mask, {v: keep-mask})
_val_cache = {}


def cap_params(W, L):
    key = (W, L)
    p = _cap_cache.get(key)
    if p is None:
        all_mask = (1 << ((W + 1) * L)) - 1
        rep = all_mask // ((1 << L) - 1)
        p = (rep, rep << (L - 1), all_mask, {})
        _cap_cache[key] = p
    return p


def solve_capacity(items, W, total_value):
    # Lane width L: values stay below 2**(L-1); the top bit is a guard
    # that makes the per-lane max carry-free.
    L = total_value.bit_length() + 1
    if L < 2:
        L = 2
    rep, high, all_mask, keeps = cap_params(W, L)
    lm1 = L - 1
    dp = 0
    for w, v in items:
        keep = keeps.get(w)
        if keep is None:
            keep = all_mask ^ ((1 << (w * L)) - 1)
            keeps[w] = keep
        cand = ((dp << (w * L)) + v * rep) & keep
        # per-lane max(dp, cand): high bit of (dp + high - cand) is set
        # exactly in lanes where dp >= cand; expand it to a lane mask.
        m = (dp + high - cand) & high
        mf = m | (m - (m >> lm1))
        dp = cand ^ ((dp ^ cand) & mf)
    return (dp >> (W * L)) & ((1 << L) - 1)


def val_params(V, L):
    key = (V, L)
    p = _val_cache.get(key)
    if p is None:
        all_mask = (1 << ((V + 1) * L)) - 1
        rep = all_mask // ((1 << L) - 1)
        p = (rep, rep << (L - 1), all_mask, {})
        _val_cache[key] = p
    return p


def solve_value(items, W, total_value):
    # dp lane v = minimum weight achieving value v, capped at INF = W + 1.
    # Lane width is a multiple of 8 so lanes extract from bytes at the end;
    # 2**(L-1) > INF + max weight keeps the per-lane min carry-free.
    INF = W + 1
    L = ((2 * W + 1).bit_length() + 1 + 7) & ~7
    if L < 16:
        L = 16
    V = total_value
    rep, high, all_mask, keeps = val_params(V, L)
    lm1 = L - 1
    inf_all = INF * rep
    dp = inf_all - INF
    for w, v in items:
        entry = keeps.get(v)
        if entry is None:
            keep = all_mask ^ ((1 << (v * L)) - 1)
            # lanes below v have no candidate: fill them with INF so the
            # per-lane min leaves dp untouched there (0 would win the min)
            entry = (keep, inf_all & ~keep)
            keeps[v] = entry
        keep, inf_low = entry
        cand = (((dp << (v * L)) + w * rep) & keep) | inf_low
        # per-lane min(dp, cand): high bit of (cand + high - dp) is set
        # where cand >= dp; take the complement lanes (cand < dp).
        mh = high ^ ((cand + high - dp) & high)
        mf = mh | (mh - (mh >> lm1))
        dp = dp ^ ((dp ^ cand) & mf)
    step = L // 8
    raw = dp.to_bytes((V + 1) * step, "little")
    for v in range(V, -1, -1):
        if int.from_bytes(raw[v * step:(v + 1) * step], "little") <= W:
            return v
    return 0


def enumerate_half(items):
    ws = [0]
    vs = [0]
    for w, v in items:
        ws += [x + w for x in ws]
        vs += [x + v for x in vs]
    return ws, vs


def solve_mitm(items, W):
    from bisect import bisect_right
    half = len(items) // 2
    ws, vs = enumerate_half(items[half:])
    pairs = sorted(zip(ws, vs))
    pw = []
    pv = []
    best = -1
    for w, v in pairs:
        if w > W:
            break
        if v > best:
            best = v
            pw.append(w)
            pv.append(v)
    ws, vs = enumerate_half(items[:half])
    ans = 0
    for w, v in zip(ws, vs):
        if w <= W:
            total = v + pv[bisect_right(pw, W - w) - 1]
            if total > ans:
                ans = total
    return ans


def solve_case(ws, vs, W):
    if ws and max(ws) <= W and sum(ws) <= W:
        return sum(vs)
    items = [(w, v) for w, v in zip(ws, vs) if w <= W and v > 0]
    if not items:
        return 0
    total_w = 0
    total_v = 0
    for w, v in items:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    n = len(items)
    if W <= 4096 and n > 4 * W:
        # More than W//w items of one weight can never all be taken:
        # keep only the most valuable W//w of each weight.
        groups = [[] for _ in range(W + 1)]
        for w, v in items:
            groups[w].append(v)
        items = []
        total_v = 0
        for w in range(1, W + 1):
            group = groups[w]
            if not group:
                continue
            k = W // w
            if len(group) > k:
                group.sort(reverse=True)
                del group[k:]
            for v in group:
                items.append((w, v))
                total_v += v
        n = len(items)
    # Rough cost model in big-int word operations vs enumeration steps.
    cap_cost = n * (W * (total_v.bit_length() + 1) // 64 + 4)
    val_cost = n * (total_v * (((2 * W + 1).bit_length() + 8) & ~7) // 64 + 4)
    if n <= 34:
        mitm_cost = (1 << (n // 2 + 1)) * 6
        if mitm_cost <= cap_cost and mitm_cost <= val_cost:
            return solve_mitm(items, W)
    if cap_cost <= val_cost:
        return solve_capacity(items, W, total_v)
    return solve_value(items, W, total_v)


def main():
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as f:
        nums = list(map(int, f.read().split()))
    out = []
    i = 1
    for _ in range(nums[0]):
        n = nums[i]
        W = nums[i + 1]
        i += 2
        ws = nums[i:i + 2 * n:2]
        vs = nums[i + 1:i + 2 * n:2]
        i += 2 * n
        out.append(str(solve_case(ws, vs, W)))
    os.makedirs("/output", exist_ok=True)
    stem = name[:-3] if name.endswith(".in") else name
    with open("/output/" + stem + ".out", "w") as f:
        f.write("\n".join(out) + "\n")


main()
