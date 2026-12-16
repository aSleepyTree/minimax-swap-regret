"""Finite checks of PROOF_MAIN §§2–3. No optimization or random sampling.

All numerators are integers. A transcendental bracket (lo, hi) encloses
the exact value after dividing both endpoints by S. These are checks of
the algebra at specified inputs, not a proof for all policies and horizons.
"""
from functools import lru_cache
from itertools import product
from math import isqrt, prod


def require(ok, label):
    if not ok:
        raise ArithmeticError(label)


def extension(n, t, b):
    """Enumerate every grid path, every rounding and every comparator.

    The binary prefix policy has constant denominator m. A history index
    (including the leading 1) chooses a distinguished action and its mass.
    """
    m = 2*n + 1
    maps = tuple(product(range(n), repeat=n))
    binary = tuple(product((0, 1), repeat=n*t))
    policies, gains = [], []
    for z in binary:
        hist = 1
        row = []
        for u in range(t):
            a = hist % n
            row.extend([m-n+1 if i == a else 1 for i in range(n)])
            for bit in z[u*n:(u+1)*n]:
                hist = 2*hist+bit
        policies.append(row)
        gains.append(tuple(sum(row[k]*(z[k-k%n+f[k%n]]-z[k])
                               for k in range(n*t)) for f in maps))
    binary_max = max(map(max, gains))
    strict = 0
    for x in product(range(b+1), repeat=n*t):
        # Direct policy extension uses only prefixes, never the current x.
        p = []
        for u in range(t):
            prefix = x[:u*n]
            scale = b**(n*(t-u))
            accum = [0]*n
            for z in product((0, 1), repeat=u*n):
                idx = sum(bit << (n*t-k-1) for k, bit in enumerate(z))
                w = prod(v if bit else b-v for bit, v in zip(z, prefix))
                for i in range(n):
                    accum[i] += w*policies[idx][u*n+i]
            require(sum(accum)*scale == m*b**(n*t), "prefix normalization")
            p.extend(v*scale for v in accum)
        direct = [sum(p[k]*(x[k-k%n+f[k%n]]-x[k]) for k in range(n*t))
                  for f in maps]
        # Independent full-path averaging. The extra factor b in the
        # common denominator accounts for the unrounded current rewards.
        avg = [0]*len(maps)
        avg_max = 0
        for z, g in zip(binary, gains):
            w = b*prod(v if bit else b-v for bit, v in zip(z, x))
            if w:
                avg_max += w*max(g)
                for j, val in enumerate(g):
                    avg[j] += w*val
        require(direct == avg, "mapwise rounding identity")
        require(max(direct) <= avg_max <= binary_max*b**(n*t+1), "rounding upper")
        strict += max(direct) < avg_max
    require(strict > 0, "no strict Jensen example")
    return (b+1)**(n*t)*len(maps), strict


S = 10**120


def up(a, b):
    return -(-a//b)


def log_unit(a, b):
    """ln(a/b) for 1 <= a/b <= 2 via the atanh expansion."""
    require(b <= a <= 2*b, "log range")
    x, y = a-b, a+b
    lo = S*x//y
    hi = up(S*x, y)
    lower = upper = 0
    for j in range(1, 262, 2):
        lower += 2*lo//j
        upper += up(2*hi, j)
        lo = lo*x*x//(y*y)
        hi = up(hi*x*x, y*y)
    # The remaining positive series is bounded by 2 z^263/(1-z^2)
    # for z=x/y <= 1/3. The variable hi bounds S z^263.
    return lower, upper+3*hi


LN2 = log_unit(2, 1)


@lru_cache(None)
def log_positive(a, b=1):
    require(a >= b > 0, "positive log domain")
    k = a.bit_length()-b.bit_length()
    if (b << k) > a:
        k -= 1
    lo, hi = log_unit(a, b << k)
    return lo+k*LN2[0], hi+k*LN2[1]


@lru_cache(None)
def parameters(n):
    lo, hi = log_positive(n)
    m = up((S+lo)**3, S**3)
    require(m == up((S+hi)**3, S**3) and m >= 2, "branching ceiling")
    return m, isqrt(2*lo*S//m), isqrt(2*hi*S//m)+1


@lru_cache(None)
def weight(n, losses, unit):
    """Enclose exp(-eta*losses/unit) by alternating Taylor polynomials."""
    _, a, b = parameters(n)
    lo, hi = a*losses//unit, up(b*losses, unit)
    squarings = 0
    while hi > S:
        lo, hi = lo//2, up(hi, 2)
        squarings += 1
    left = right = term_lo = term_hi = S
    for k in range(1, 92):
        term_lo = term_lo*lo//(k*S)
        term_hi = up(term_hi*hi, k*S)
        if k % 2:
            left -= term_hi
            if k < 91:
                right -= term_lo
        else:
            left += term_lo
            right += term_hi
    # Degrees 91 and 90 give respectively lower and upper endpoints.
    for _ in range(squarings):
        require(left > 0, "squaring domain")
        left, right = left*left//S, up(right*right, S)
    require(0 < left <= right and right-left <= 10**10, "weight bracket")
    return left, right


def partition(rewards, size):
    return [tuple(map(sum, zip(*rewards[s:s+size])))
            for s in range(0, len(rewards), size)]


def multiscale(rewards, b):
    """Simulate all levels. Rewards are integer multiples of 1/b."""
    t, n = len(rewards), len(rewards[0])
    m, eta_lo, _ = parameters(n)
    h = 0
    child = 1
    gains = [[0]*n for _ in range(n)]
    b0 = prev = sum(map(max, rewards))
    error = 0
    while child*m <= t:
        h += 1
        block = child*m
        children = partition(rewards, child)
        parents = partition(rewards, block)
        curr = sum(map(max, parents))
        level = [[0]*n for _ in range(n)]
        for u, reward_sum in enumerate(parents):
            width = min(t-u*block, block)
            losses = [0]*n
            actual_lo = 0
            for r in children[u*m:(u+1)*m]:
                weights = [weight(n, v, child*b) for v in losses]
                lower, upper = map(sum, zip(*weights))
                for i, (a, z) in enumerate(weights):
                    p_lo, p_hi = S*a//upper, up(S*z, lower)
                    require(0 <= p_hi-p_lo <= 10**20, "prediction bracket")
                    actual_lo += p_lo*r[i]
                    for j in range(n):
                        diff = r[j]-r[i]
                        level[i][j] += diff*(p_hi if diff > 0 else p_lo)
                    # Only full child updates can affect a future prediction.
                    losses[i] += child*b-r[i]
            slack = eta_lo if width == block else S
            require(S*max(reward_sum)-actual_lo <= width*b*slack,
                    "external regret on block")
        bound = S*(prev-curr) + b*((t-t%block)*eta_lo + (t%block)*S)
        require(sum(map(max, level)) <= bound, "level telescoping")
        for i, row in enumerate(level):
            for j, val in enumerate(row):
                gains[i][j] += val
        error += block
        prev, child = curr, block
    require(h >= 1, "no full level")
    rhs = S*(b0-prev)+b*(h*t*eta_lo+S*error)
    require(sum(map(max, gains)) <= rhs <= t*b*(3*S+h*eta_lo),
            "uniform mixture, equation (2)")
    return h


def conversion():
    checks = 0
    for n in (2, 3, 5, 10, 128, 2**16, 2**32, 2**128, 2**512):
        m, _, eta_hi = parameters(n)
        log_m = log_positive(m)[1]
        j_lo = S+log_positive(S+log_positive(n)[0], S)[0]
        require(log_m <= 3*j_lo, "log branching factor")
        horizons = {1, n*n}
        power = m
        while power <= n*n:
            horizons.update((power-1, power, min(power+1, n*n)))
            power *= m
        for t in horizons:
            d = 0
            while m**(d+1) <= t:
                d += 1
            scale = S+log_positive(t)[1]
            if d:
                require(sum(m**h for h in range(1, d+1)) <= 2*t, "partial blocks")
                require((3*S+d*eta_hi)*scale <= 50*d*S*j_lo, "rate conversion")
            else:
                require(scale <= 4*j_lo, "depth zero")
            checks += 1
    return checks


def run():
    tests = [extension(*case) for case in ((2, 3, 2), (3, 2, 2))]
    print(f"Binary extension | {sum(x for x, _ in tests)} exact path-map "
          f"identities, {sum(y for _, y in tests)} strict Jensen paths")
    for z in product(product((0, 1), repeat=2), repeat=5):
        multiscale(z, 1)
    cases = ((2, 26), (2, 124), (2, 125), (2, 619), (3, 234),
             (4, 16), (5, 25), (12, 144))
    depths = []
    for n, t in cases:
        rewards = [tuple((u*u+3*i*u+5*i+u//7) % 12 for i in range(n))
                   for u in range(t)]
        depths.append(multiscale(rewards, 11))
    require(depths == [2, 2, 3, 3, 2, 1, 1, 1], "unexpected coverage")
    print(f"Multiscale | 1024 binary paths (N=2,T=5), {len(cases)} rational "
          f"paths at depths 1–3, {conversion()} rate checks, integer brackets")


if __name__ == "__main__":
    run()
