"""Finite audits for PROOF_SQRT. Exact conditioning, 120-digit nonlinear tests."""
from fractions import Fraction as Q
from itertools import product
from mpmath import mp

def check(condition, name):
    if not condition:
        raise ValueError(name)

def real(x):
    if isinstance(x, Q):
        return mp.mpf(x.numerator)/x.denominator
    return mp.mpf(x)

def le(x, y, name):
    check(mp.isfinite(x) and mp.isfinite(y) and x <= y+mp.mpf("1e-95"), name)

def eq(x, y, name):
    le(abs(x-y), 0, name)

def posterior_tree(mode):
    """A finite joint law. Prefix bits are encoded by two distinct reward vectors."""
    size, depth = 3, 3
    indices = range(size)
    paths = list(product((0,1),repeat=depth))
    maps = list(product(indices, repeat=size))
    if mode == "reducible":
        # A transient row and two closed classes. Stationary law omits one class.
        maps = [(0, 1, i) for i in indices]
    atoms = []
    for h in paths:
        for z,f in enumerate(maps):
            # Non-product integer weights range over many probability bands.
            exp = (13*z+z*z+sum((11+i*17)*(z+1)**(i+1)*s for i,s in enumerate(h))) % 93
            if mode == "positive" and f[2] != 2:
                exp += 40
            atoms.append((h,f,(1+z)*2**exp))
    mass, kernel = {}, {}
    for t in range(depth+1):
        for h in product((0,1),repeat=t):
            sub = [(f,w) for path,f,w in atoms if path[:t] == h]
            mass[h] = sum(w for _,w in sub)
            kernel[h] = [[Q(sum(w for f,w in sub if f[i]==j),mass[h])
                          for j in indices] for i in indices]
    play = {}
    for h,q in kernel.items():
        if len(h)==depth:
            continue
        if mode == "reducible":
            p = [Q(1),Q(0),Q(0)]
        else:
            # Cofactors of I-Q for three states.
            tree = []
            for i in indices:
                j,l = (i+1)%3,(i+2)%3
                tree.append(q[j][i]*q[l][i]+q[j][l]*q[l][i]+q[j][i]*q[l][j])
            p = [x/sum(tree) for x in tree]
        check(sum(p)==1 and min(p)>=0, "stationary simplex")
        check(all(sum(p[i]*q[i][j] for i in indices)==p[j] for j in indices),
              "stationarity")
        play[h] = p
        direct, cov = 0,0
        for i,j in product(indices, repeat=2):
            check(q[i][j] == sum(Q(mass[h+(u,)],mass[h])*kernel[h+(u,)][i][j]
                                 for u in (0,1)), "row martingale")
        for u in (0,1):
            nxt = h+(u,)
            r = (u,1-u,u)
            for i in indices:
                for j in indices:
                    cov += p[i]*mass[nxt]*(kernel[nxt][i][j]-q[i][j])*r[j]
        for path,f,w in atoms:
            if path[:len(h)] == h:
                u = path[len(h)]
                r = (u,1-u,u)
                direct += w*sum(p[i]*(r[f[i]]-r[i]) for i in indices)
        check(cov==direct, "dual cancellation (1)")
    return paths, mass, kernel, play

def f(z):
    return z/(1-mp.log(z))**2 if z else mp.zero

def band(x,k):
    if not x:
        return False
    L = -mp.log(x)
    return L<1 if k==0 else k<=L<2*k

def fk(x,k):
    # Integral with a tangent extension at exp(-3k).
    a = mp.exp(-3*k)
    if x <= a:
        return 2*k*x
    z = min(x,mp.exp(-k))
    return z*(1-mp.log(z)-k)-a

def potential(row,k):
    if k==0:
        return 1-sum(x*x for x in row)
    return mp.root(sum(fk(x,k) for x in row)/(2*k),3)

def audit(mode):
    paths,mass,kernel,play = posterior_tree(mode)
    ix = range(3)
    kernels = {h:[[real(x) for x in row] for row in q] for h,q in kernel.items()}
    scales = [0,1,2,4,8,16,32,64,128]
    change, drop, bins = {}, {}, set()
    for h in play:
        for i in ix:
            x = kernels[h][i]
            check(all(sum(band(z,k) for k in scales)==(z>0) for z in x), "band coverage")
            children = [(real(Q(mass[h+(u,)],mass[h])),kernels[h+(u,)][i]) for u in (0,1)]
            for k in scales:
                jj = [j for j in ix if band(x[j],k)]
                if jj:
                    bins.add(k)
                b = sum(prob*sum(abs(y[j]-x[j]) for j in jj) for prob,y in children)
                B = potential(x,k)-sum(prob*potential(y,k) for prob,y in children)
                le(0,B,"concavity")
                if k:
                    v = sum(z for z in x if z<=mp.exp(-real(k)/2))+mp.exp(-real(k)/2)
                    le(potential(x,k)**3,v,"truncated entropy cap")
                    le(b*b,96*k*mp.root(v,3)**5*B,"band charge (9)")
                else:
                    le(b*b,3*B,"large entries")
                change[h,i,k],drop[h,i,k] = b,B
    second = {(i,k):0 for i in ix for k in scales}
    for path in paths:
        hist = [path[:t] for t in range(len(path)+1)]
        A = [[max(kernels[h][i][j] for h in hist) for j in ix] for i in ix]
        cap = [1+sum(map(f,row)) for row in A]
        W = mp.matrix([[f(A[i][j])/cap[i] for j in ix] for i in ix])
        seed = mp.matrix([32*mp.exp(z/16) for z in cap])
        r = mp.lu_solve(mp.eye(3)-W.T/2,seed)
        R = [r[i]/cap[i] for i in ix]
        le(sum(r),2*sum(seed),"resolvent mass")
        for j in ix:
            le(mp.exp(cap[j]/32),R[j],"row floor")
            eq(sum(R[i]*f(A[i][j]) for i in ix),2*(r[j]-seed[j]),"column identity")
            for k in scales:
                S = sum(drop[h,j,k] for h in hist[:-1])
                second[j,k] += real(Q(mass[path],mass[()]))*S**2
        for h in hist[:-1]:
            p = list(map(real,play[h]))
            q = kernels[h]
            Z = [mp.log(R[i]/p[i]) if p[i] else None for i in ix]
            flow1 = flow2 = up = down = 0
            for i,j in product(ix, repeat=2):
                weight = p[i]*q[i][j]
                if not weight:
                    continue
                check(p[j]>0,"stationary support")
                L = -mp.log(q[i][j])
                flow1 += weight*mp.exp(Z[i]-Z[j])/(2*cap[j]*(1+L)**2)
                flow2 += weight*mp.exp(L-Z[j])
                diff = mp.root(Z[i],4)**3-mp.root(Z[j],4)**3
                up += weight*max(0,-diff)
                down += weight*max(0,diff)
            le(flow1,1,"first exponential bound (5)")
            le(flow2,1,"second exponential bound (5)")
            eq(up,down,"stationary drift (6)")
            for k in scales[1:]:
                v = [sum(z for z in row if z<=mp.exp(-real(k)/2))+mp.exp(-real(k)/2)
                     for row in q]
                a = [1+mp.log(z) for z in R]
                d = sum(p[i]*change[h,i,k] for i in ix)
                A1 = sum(p[i]**2*mp.root(v[i],3)**5/a[i]**2 for i in ix)
                A2 = sum(a[i]**2*drop[h,i,k] for i in ix)
                le(d*d,96*k*A1*A2,"weighted Cauchy")
    for z in second.values():
        le(z,2,"predictable sum second moment (10)")
    if mode == "positive":
        check({0,1,2,4,8,16} <= bins, "insufficient scales tested")
    print(f"Posterior {mode} law | {len(play)} prefixes, {len(paths)} paths, occupied bands {sorted(bins)}")

def run():
    with mp.workdps(120):
        check(mp.dps>=100, "precision")
        audit("positive")
        audit("reducible")
        for k in (1,2,4,16,256,1024):
            for exponent in (real(k),real(3*k)/2,real(2*k)):
                x = mp.exp(-exponent)
                for ratio in (0,Q(1,4),Q(3,4),Q(99,100)):
                    y = x*real(ratio)
                    gap = fk(x,k)+(exponent-k)*(y-x)-fk(y,k)
                    le((1-real(ratio))**2/4,gap/x,"relative downward curvature")
        print("Nonlinear audit | 120 decimal digits, absolute tolerance 1e-95, curvature through k=1024")

if __name__ == "__main__":
    run()
