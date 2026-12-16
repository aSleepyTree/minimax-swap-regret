"""Pre-proof survival experiment. Coins choose one map for the entire game.

The root earns 1/4. A uniformly random digit string of length k-1
selects a last survivor. At a boundary only actions whose next digit
matches the next secret digit stay active. The leaf rewards are 3/4
plus or minus a fair 1/4. Its representative wins a uniform leaf round.
These are actual [0,1] reward arrays for the original game. This first
version tests the mechanism before the final stopped-walk construction.
"""
from fractions import Fraction as Q
from itertools import product


def probe(b=4, k=2, B=2, mix=Q(1,8)):
    """Return worst conditional gain at each round, over all histories and sources.

    Signs of other leaves are integrated out. They are independent of all
    variables in the current gain, including the nested root survival sets.
    """
    n = b**(k-1)
    costs = [{} for _ in range(B*k)]
    unit = 4*B
    root = B
    m, d = mix.numerator, mix.denominator
    for winner in range(n):
        life = [sum(i//b**(k-j) == winner//b**(k-j)
                    for j in range(1,k+1)) for i in range(n)]
        for j in range(k):
            for signs in product((-1,1), repeat=B):
                # The realized root rewards in children strictly before j
                # determine which survival sets have already been revealed.
                past = tuple(min(l,j) for l in life)
                for u,s in enumerate(signs):
                    table = costs[j*B+u]
                    h = (past, signs[:u])
                    if u:
                        h += (tuple(l>j for l in life),)
                    champ = 3*B+s*sum(signs)
                    r = [root*int(l>j) for l in life]
                    r += [B*(3+v*s)*int(l==j) for l in range(k) for v in (-1,1)]+[0]
                    comp = [champ*int(l==j+1) for l in life]
                    comp += [champ*int(l==j) for l in range(k) for _ in range(2)]+[root]
                    vec = table.setdefault(h,[0]*(len(r)+1))
                    vec[0] += 1
                    for i,(x,y) in enumerate(zip(r,comp),1):
                        vec[i] += m*root+(d-m)*y-d*x
    return tuple(min(Q(min(z[1:]),d*unit*z[0]) for z in table.values())
                 for table in costs)


if __name__ == '__main__':
    for b,k,B in [(2,2,2),(4,2,2),(4,3,1),(4,2,3),(4,2,4),(4,2,8)]:
        v=probe(b,k,B)
        print(f'b={b} k={k} B={B} min conditional gaps',*(str(z) for z in v))
