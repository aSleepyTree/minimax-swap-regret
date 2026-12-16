"""Exact scalar checks. No finite grid is used in place of the asymptotic proof."""
from fractions import Fraction as Q
from math import factorial
from verify_multiscale import S, log_positive


def require(ok, label):
    if not ok:
        raise ArithmeticError(label)


def run():
    # Geometric-series check for log 2. Also used to test change of bases.
    l2,u2 = (Q(v,S) for v in log_positive(2))
    require(Q(2,3)<l2<u2<Q(7,10), "log 2 enclosure")
    require(1+18+2/l2 < 22, "uniform depth coefficient")
    require(Q(3,64*704) > Q(1,16000), "lower coefficient")
    require(48*2 <= 704 == 32*22, "batch coefficient")
    require(2*2*(4*2+8)*2**2 == 2**8, "height induction base")
    # For s>=2 the width growth ratio is bounded by substituting
    # (s+1)/s <= 3/2 and (s+3)/(s+2) <= 5/4.
    require(2*Q(3,2)*Q(5,4) < 16, "height induction")
    x = Q(1,2)
    require(16*x*(1+x)/(1-x)**3 == 96, "binary cost")
    require(Q(98,128)+Q(1,8)<1 and Q(99,128)<1, "action slack")
    require(4*u2<3, "high accuracy boundary")
    # Dyadic charge: exact powers and strict convergence.
    a,b = Q(3,4),Q(1,3)
    require(1+Q(2,3) == 2-b, "row exponent")
    require((1-a*(2-b))/2 == -Q(1,8), "dyadic norm exponent")
    require(2*8*u2<16 and Q(2,256)<Q(1,16), "large k inequality at 256")
    require(Q(5,16)<l2, "geometric exponential moment")
    # Integral of z^-2 + 2 z^-3 over [1,infinity).
    require(Q(1,2-1)+Q(2,3-1)==2, "Doob integral")
    # D_f(x,y) uses integration of (u-y)/x over width (x-y)/2.
    require(Q(1,2)-Q(1,8)>=Q(1,4), "downward curvature constant")
    require(4*3*2*4==96, "band coefficient")
    # A noncritical but independent check of the geometric tail for exp.
    t = Q(5,16)
    upper = sum(t**i/factorial(i) for i in range(12))+t**12/factorial(12)/(1-t/13)
    require(upper<2, "exponential moment ratio")
    require(Q(16,9)/(1-Q(8,11))<8, "row weight moment")
    require(Q(8,3)**3>16 and 2*32*8*16==8192, "fourth moment")
    require(8192*2==128**2, "future weights")
    require(u2+4/Q(8,3)<3 and 1+6*u2+9+3<18, "power drift")
    require(Q(11,32)**4<Q(1,4**3) and Q(7,32)**4>Q(1,8**3), "jump")
    require(16+4+18*8+2<=256 and 2**4*256**3 < 256**4, "flow constant")
    require(2**5<4**3 and 256**5<(2**14-4)**3, "row sum")
    require(96*2**14*128<=2**28 and Q(16,15)**8<2, "dyadic sum")
    require(2+16*2**14<=2**19 and 4*2**19==2**21, "upper coefficient")
    require(18*(1+1/l2)<45, "tree coefficient")
    print("Explicit upper | square-root coefficient 2^19, simultaneous coefficient 2^21")
    print("Scalar checks | exact lower coefficient 1/16000, dyadic L2 exponent -1/8, geometric slack verified")
