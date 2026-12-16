"""Finite exact checks for PROOF_CONVERSE.md. Run with python3 -B verify_lower.py."""

from fractions import Fraction as Q
from itertools import product
from math import comb, isqrt


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def boundary(B):
    return 1 + isqrt(4 * B - 1)


def stopped_walk(B):
    """Forward counts of prefixes, backward sums over all terminal continuations."""
    L = boundary(B)
    counts = [{0: 1}]
    for _ in range(B):
        nxt = {}
        for x, count in counts[-1].items():
            for s in (-1, 1):
                y = x + s if abs(x) < L else x
                nxt[y] = nxt.get(y, 0) + count
        counts.append(nxt)
    paths = 1 << B
    hits = sum(c for x, c in counts[B].items() if abs(x) == L)
    live = sum(c << (B - t) for t in range(B)
               for x, c in counts[t].items() if abs(x) < L)
    check(sum(counts[B].values()) == paths and 4 * hits <= paths, ("hits", B))
    check(live == sum(c * x * x for x, c in counts[B].items()), ("variance", B))
    check(4 * live >= 3 * B * paths, ("live", B))

    # At termination the probability of the + representative is (L+x)/(2L).
    # Each entry sums its numerator over all continuations of this prefix.
    plus = {x: L + x for x in counts[B]}
    states = 0
    for t in reversed(range(B)):
        half = 1 << (B - t - 1)
        before = {}
        for x in counts[t]:
            if abs(x) == L:
                before[x] = 2 * plus[x]
                continue
            before[x] = plus[x + 1] + plus[x - 1]
            wins = plus[x + 1] + (2 * L * half - plus[x - 1])
            gain = Q(wins, 4 * L * half) - Q(1, 2)
            check(gain == Q(1, 2 * L), ("leaf gain", B, t, x))
            states += 1
        plus = before
    check(plus[0] == L * paths, ("unbiased representative", B))
    return states


def survivor_chains(k, compress):
    """Yield nested sets and exact multiplicities for b=16, k=2 or 3."""
    pool = tuple(range(16 ** (k - 1)))
    if k == 2:
        if compress:
            # Keep only source 0. All other winning identities are equivalent.
            yield (pool, (0,)), 1
            yield (pool, (1,)), 15
        else:
            for i in pool:
                yield (pool, (i,)), 1
    elif k == 3:
        check(compress, "three children require symmetry reduction")
        # Relabelings fixing source 0 act transitively on first draws with
        # the same membership of 0. Keep one representative per class and
        # enumerate every possible final survivor. Full past observations
        # are relabeled by the same permutation. Only root row 0 is tested
        # in this case, and it represents any prespecified root source.
        for first, weight in [(0, comb(255, 15)), (1, comb(255, 16))]:
            middle = pool[first:first + 16]
            for i in middle:
                yield (pool, middle, (i,)), weight
    else:
        raise ValueError(k)


def one_level(k, B, compress):
    """Group joint paths by observable prefixes. Integrate the fixed map coins."""
    L = boundary(B)
    gamma = min(Q(1, 32), Q(1, 2 * L))
    delta = gamma / 2
    check(delta.numerator == 1, "override scaling")
    d = delta.denominator
    unit = 8 * L
    root = 3 * unit // 8
    rows = range(1) if compress else range(16)
    tables = [{} for _ in range(k * B)]
    survival = {}
    total = 0
    for chain, weight in survivor_chains(k, compress):
        total += weight
        last = [max(j for j, group in enumerate(chain) if i in group) for i in rows]
        for j in range(k - 1):
            for i in rows:
                if i in chain[j]:
                    counts = survival.setdefault((chain[:j + 1], i), [0, 0])
                    counts[int(i in chain[j + 1])] += weight
        for signs in product((-1, 1), repeat=k * B):
            history = ()
            for j, group in enumerate(chain):
                terminal = 0
                observed = []
                for s in signs[j * B:(j + 1) * B]:
                    observed.append(s if abs(terminal) < L else 0)
                    terminal += observed[-1]
                for u, sign in enumerate(observed):
                    table = tables[j * B + u]
                    if not sign:
                        # All rewards vanish. Liveness is determined by the past.
                        check(table.get(history) is None, "live and stopped prefixes coincide")
                        table[history] = None
                        history += (None,)
                        continue
                    # Scaled by unit. The same terminal determines the
                    # representative distribution throughout this leaf.
                    champ = 4 * (L + sign * terminal)
                    rewards = [root * (i in group) for i in rows]
                    targets = [champ * (end == j) for end in last]
                    for leaf in range(k):
                        for label in (-1, 1):
                            rewards.append(unit * (leaf == j and label == sign))
                            targets.append(champ * (leaf == j))
                    rewards.append(0)  # spare
                    targets.append(root)
                    if history not in table:
                        table[history] = [0] * (1 + len(rewards))
                    sums = table[history]
                    check(sums is not None, "stopped and live prefixes coincide")
                    sums[0] += weight
                    for i, (r, g) in enumerate(zip(rewards, targets), 1):
                        sums[i] += weight * ((d - 1) * g + root - d * r)
                    # Each enumerated set is a consecutive interval, so
                    # endpoints encode its entire observation without loss.
                    history += ((group[0], group[-1], sign),)
    check(total == (16 if k == 2 else comb(256, 16) * 16), ("chain mass", k))
    check(all(drop == 15 * keep for drop, keep in survival.values()), ("thinning", k))
    worst_sum = 0
    minimum = Q(1)
    for table in tables:
        for sums in table.values():
            if sums is not None:
                smallest = min(sums[1:])
                worst_sum += smallest
                minimum = min(minimum, Q(smallest, d * unit * sums[0]))
    check(minimum >= gamma / 8, ("conditional gain", k, B, minimum))
    value = Q(worst_sum, total * (1 << (k * B)) * d * unit)
    check(value >= Q(3 * k * B, 32) * gamma, ("total gain", k, B))
    return sum(map(len, tables)), minimum


def two_levels():
    """D=2, binary nodes, one live round per leaf. Test all tagged rows.

    Index the three independent survivors by whether they equal the tagged
    action in their own pool. This quotients all other labels by permutations
    fixing those tags. Rows include both actions of each leaf and a spare.
    """
    tables = [{} for _ in range(4)]
    for root, left, right in product((0, 1), repeat=3):
        weight = (1 if root else 31)*(1 if left else 15)*(1 if right else 15)
        for outcomes in product((0, 1), repeat=4):
            past = ()
            for t, bit in enumerate(outcomes):
                j, sub = divmod(t, 2)
                # Units of 1/64. a2=23/64, a1=26/64. Given the outcome,
                # the integrated representative earns 3/4 for B=1.
                r = [23*int(j == 0 or root)]
                dest = [26*int(j == root)]
                for side, survivor in enumerate((left, right)):
                    r.append(26*int(side == j and (sub == 0 or survivor)))
                    dest.append(48*int(side == j and sub == survivor))
                for leaf in range(4):
                    for label in range(2):
                        r.append(64*int(leaf == t and label == bit))
                        dest.append(48*int(leaf == t))
                r.append(0)
                dest.append(23)
                acc = tables[t].setdefault(past, [0]*13)
                acc[0] += weight
                for i, (x, y) in enumerate(zip(r, dest), 1):
                    acc[i] += weight*(127*y + 23 - 128*x)
                past += (tuple(r),)
    minimum = Q(1)
    for table in tables:
        check(sum(v[0] for v in table.values()) == 32*16**2*2**4, "joint mass")
        for v in table.values():
            minimum = min(minimum, Q(min(v[1:]), 128*64*v[0]))
    check(minimum == Q(23, 8192) >= Q(1, 512), "two-level conditional gap")
    print(f"Two-level tree | {sum(map(len, tables))} prefix classes, minimum {minimum}")


def budget(N, T):
    """Count actions level by level without materializing any tree."""
    n = N.bit_length() - 1
    m = max(0, min(T, N // 128).bit_length() - 1)
    q = 1 << m
    B = T // q
    check(q == 1 or 128 * q <= N, "leaf budget")
    check(2 * q > T or 256 * q > N, "maximal power of two")
    check(256 * q >= min(T, N) and T <= 2 * q * B <= 2 * T, "rounding")
    check(B * N <= 256 * max(N, T) and boundary(B) ** 2 <= 9 * B, "leaf length")
    s = max(1, (n.bit_length() - 1) // 4)
    K = 1 << s
    H = (4 * s + 8) * K
    if s >= 2:
        check(2 * s * H <= 1 << (4 * s) <= n, ("width", n))
    binary = m if s == 1 else (H if 2 * m > n else 0)
    check(0 <= binary <= m, ("bottom levels", n, m))
    levels, rem = divmod(m - binary, s)
    arities = [2] * binary + [K] * levels + ([1 << rem] if rem else [])
    D = len(arities)
    check(D <= m <= n and D * s <= s + 2 * m, ("depth", n, m))
    nodes = q
    bottom_cost = wide_cost = wide_nodes = 0
    for h, k in enumerate(arities, 1):
        nodes, extra = divmod(nodes, k)
        check(extra == 0, "nonintegral level")
        pool = (16 * min(D, h * h)) ** (k - 1)
        if h <= binary:
            bottom_cost += nodes * pool
        else:
            check(pool <= 1 << H, "wide pool")
            wide_nodes += nodes
            wide_cost += nodes * pool
    check(nodes == 1 and wide_nodes <= q >> binary, "tree size")
    check(bottom_cost <= 96 * q, "binary cost")
    check(wide_cost <= q if binary else 8 * wide_cost <= N, "wide cost")
    check(2 * q + bottom_cost + wide_cost <= N, ("action count", n, m))
    return set(arities)


def run():
    lengths = [*range(1, 13), 64, 65, 257]
    states = sum(stopped_walk(B) for B in lengths)
    print(f"Stopped walks: {len(lengths)} lengths, {states} live states checked")
    depths = [*range(1, 33), 64, 255, 256, 257, 1024]
    for D in depths:
        child = Q(1, 2)
        for h in range(1, D + 1):
            parent = child - Q(1, 16 * D) - Q(1, 16 * h * h)
            b = 16 * min(D, h * h)
            check(Q(b - 1, b) * child - parent >= Q(1, 32 * D), ("gap", D, h))
            check(parent >= Q(5, 16), ("root reward", D, h))
            child = parent
    print(f"Internal rewards: {sum(depths)} levels across {len(depths)} depths")
    for k, B, compress in [(2, 4, False), (2, 6, True), (3, 3, True)]:
        prefixes, minimum = one_level(k, B, compress)
        kind = "prefix classes" if compress else "prefixes"
        print(f"Survivors: k={k}, B={B}, {prefixes} {kind}, minimum live gain {minimum}")
    two_levels()
    cases = 0
    arities = set()
    for n in (*range(1, 17), 31, 63, 127, 255, 256, 257, 511, 1023, 4095, 4096, 4097):
        for N in sorted({1 << n, (1 << n) + 1, (2 << n) - 1}):
            horizons = {1, N, N + 1, N * N + 1}
            for m in {1, 2, 3, 4, n // 2, n - 7}:
                if m > 0:
                    horizons.update([(1 << m) - 1, 1 << m, (2 << m) - 1, 2 << m])
            for T in sorted(horizons):
                arities.update(budget(N, T))
                cases += 1
    check({2, 4, 8} <= arities, "missing arity")
    print(f"Action budgets: {cases} (N,T) cases, arities {sorted(arities)}")


if __name__ == "__main__":
    run()
