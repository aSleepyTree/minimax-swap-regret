"""Small mixed swap games. Search in floating point, certify both sides in Q."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key] = '1'
from fractions import Fraction as Q
from itertools import product
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

def require(ok, why):
    if not ok:
        raise ValueError(why)

def solve(n,t):
    actions = range(n)
    losses = tuple(product((0,1),repeat=n))
    nodes = {h: i for i,h in enumerate(h for k in range(t) for h in product(losses,repeat=k))}
    paths = tuple(product(losses,repeat=t))
    swaps = tuple(product(actions,repeat=n))
    m = n*len(nodes)
    row,col,data = [],[],[]
    for r,(seq,phi) in enumerate(product(paths,swaps)):
        for k,ell in enumerate(seq):
            for i,j in enumerate(phi):
                z = ell[i]-ell[j]
                if z:
                    row.append(r)
                    col.append(nodes[seq[:k]]*n+i)
                    data.append(z)
        row.append(r)
        col.append(m)
        data.append(-1)
    A = coo_matrix((data,(row,col)),shape=(len(paths)*len(swaps),m+1)).tocsr()
    B = coo_matrix(([1]*m,([j//n for j in range(m)],range(m))),shape=(len(nodes),m+1))
    sol = linprog([0]*m+[1],A_ub=A,b_ub=[0]*A.shape[0],A_eq=B,b_eq=[1]*len(nodes),
                  method='highs-ds',options={'presolve': True})
    require(sol.success,sol.message)
    rat = lambda x: Q(float(x)).limit_denominator(10**6)
    p = list(map(rat,sol.x[:-1]))
    q = list(map(rat,-sol.ineqlin.marginals))
    require(min(p)>=0 and all(sum(p[j:j+n])==1 for j in range(0,m,n)),'policy simplex')
    require(min(q)>=0 and sum(q)==1,'prior simplex')
    # Upper via row maximization for every possible adaptive play path.
    upper = max(sum(max(sum(p[n*nodes[seq[:k]]+i]*(ell[i]-ell[j])
                           for k,ell in enumerate(seq)) for j in actions)
                    for i in actions) for seq in paths)
    # Lower via an oblivious joint prior over paths and one fixed map per sample.
    cost = [Q(0)]*m
    for mass,(seq,phi) in zip(q,product(paths,swaps)):
        if mass:
            for k,ell in enumerate(seq):
                for i,j in enumerate(phi):
                    cost[n*nodes[seq[:k]]+i] += mass*(ell[i]-ell[j])
    lower = sum(min(cost[j:j+n]) for j in range(0,m,n))
    require(lower==upper, f'gap {lower} to {upper}')
    return lower,upper

if __name__ == '__main__':
    for n,t in ((2,1),(2,2),(2,3),(2,4),(3,1),(3,2),(3,3),(4,2)):
        print(n,t,*solve(n,t),flush=True)
