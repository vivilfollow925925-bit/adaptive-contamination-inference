"""Check all numerical comparisons of the finite separation using exact fractions.
The proof of the confidence statement uses probability arguments in the paper.
Run with Python 3.10+ and the standard library.
"""
from fractions import Fraction as F
from math import comb, factorial


def upper():
    n = 3072
    e, a, b, lam = F(1,64), F(99,100), F(1,100), F(7,100)
    t, radius = F(1,20), F(37,1000)
    assert (2*t+radius)*lam < min(a,b)
    assert sum(F(369,100)**k/factorial(k) for k in range(12)) > 40
    cut = F(369,100*n)+(1-e)*lam**2/(4*a)+e*b
    bound = radius*lam-lam**2*(t**2+radius**2)/(2*(1-b))
    assert cut < F(258,100000) < bound
    assert bound-cut == F(786227,158400000000)
    # At either tested endpoint the mean increment is lam*radius and the
    # second moment is lam^2 times the empirical variance plus the shift term.
    for i in range(n+1):
        mean = t*F(2*i-n,n)
        for v in (-1,1):
            left = lam*(radius+v*(mean+t))
            right = lam*(radius+v*(mean-t))
            assert max(abs(left),abs(right)) < b
            assert ((n-i)*left+i*right)/n == lam*radius
            assert ((n-i)*left**2+i*right**2)/n <= lam**2*(t**2+radius**2)
    print('Exact upper certificate. Counts',n+1,'signs',2,'width',2*radius,
          'strict log margin at least',bound-cut)
    return 2*radius


def lower():
    n, k, t, r = 3072, 48, F(1,20), F(1,80)
    assert k == n//64
    g2 = r*(1-(1-r)*t*t)/(1-r)
    assert (1-r)*t*t+g2/r-g2 == 1
    # Exact integer binomial sum and independent recursion.
    rho = F(sum(comb(n,i)*79**(n-i) for i in range(k+1)),80**n)
    mass = (1-r)**n
    acc = mass
    for i in range(k):
        mass *= F(n-i,i+1)*r/(1-r)
        acc += mass
    assert acc == rho
    assert rho > F(945,1000)
    assert 1-F(1,10)/rho > F(894,1000)
    assert 4*g2 > F(2247,10000)**2
    print('Exact lower certificate. Erasure probability above 0.945,',
          'diameter above 0.2247 with probability above 0.894.')
    return 4*g2


def constants():
    # Bounds for the probability budgets and grid/pilot constants.
    # 2.718 < exp(1) < 2.719, certified by a partial sum and a geometric tail.
    partial = sum(F(1,factorial(i)) for i in range(8))
    assert partial > F(2718,1000)
    assert partial + F(1,factorial(8))*F(9,8) < F(2719,1000)
    assert F(11,4)**4>F(2719,1000)**4
    pi_upper = F(1,8)+F(1000,2718)**4
    assert 30*(F(1,3)-pi_upper)**2>1
    assert 22*(F(1,2)-F(1,11)-F(1,12)-F(1,9))**2>1
    assert 1-F(1,3)-F(1,15)-F(1,12)>F(1,2)
    assert (1-F(1000,2718))*F(63,64)>F(1,2)
    # log 4 >= 4/3 by integrating the tangent to 1/x over [1,2].
    assert (4*F(4,3)-3)/2>=1
    # Worst overlap at delta=1/8. Raising positive quantities avoids logs.
    assert F(5,2)**1023 > 1024**128
    assert (6*72)**2*2 < 612**2 and (4*24)**2*2 < 136**2
    assert 384*17**2 < 334**2
    assert (F(8000,17)-216)**2>80**2*10
    assert 2080-334*5>0 and (2080-334*5)**2>2*17**4
    assert 6*(8000+2080)<62000
    print('Auxiliary numerical comparisons passed.')


if __name__ == '__main__':
    assert 9*upper()**2 < lower()
    constants()
