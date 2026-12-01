#!/usr/bin/env python3
"""Independent audit for order-statistic product extendibility. No author code imported or executed.

Exact rational arithmetic except the explicitly labelled high-precision exponential
checks. Occupancy classes cover every labelled cell tuple by symmetry. This is
finite evidence; the referee report separately audits the measurable proof.
"""
from fractions import Fraction as F
from itertools import product, combinations, combinations_with_replacement
from collections import Counter
from math import prod, comb, factorial
from pathlib import Path
import random
import hashlib
import json
import sympy as sy
import mpmath as mp

SEED = 20261201489
rng = random.Random(SEED)
counts = Counter()
stats = Counter()


def check(category, statement):
    counts[category] += 1
    if not statement:
        raise AssertionError(category)


def psd(matrix):
    """Exact symmetric elimination with diagonal pivoting and zero-row checks."""
    a = [list(map(F, row)) for row in matrix]
    while a:
        if any(a[i][i] < 0 for i in range(len(a))):
            return False
        p = max(range(len(a)), key=lambda i: a[i][i])
        if a[p][p] == 0:
            return all(v == 0 for row in a for v in row)
        ids = [i for i in range(len(a)) if i != p]
        a = [[a[i][j] - a[i][p]*a[p][j]/a[p][p] for j in ids] for i in ids]
    return True


def compact_test(b):
    """Convert homogeneous entries to ordinary moments on compact [0,1]."""
    d = len(b)-1
    mu = [sum(comb(d-k, j)*b[k+j] for j in range(d-k+1)) for k in range(d+1)]
    r = d//2
    if d % 2:
        mats = [[[mu[i+j+1] for j in range(r+1)] for i in range(r+1)],
                [[mu[i+j]-mu[i+j+1] for j in range(r+1)] for i in range(r+1)]]
    else:
        mats = [[[mu[i+j] for j in range(r+1)] for i in range(r+1)],
                [[mu[i+j+1]-mu[i+j+2] for j in range(r)] for i in range(r)]]
    return all(psd(a) for a in mats)


def direct_test(b):
    d = len(b)-1
    r = d//2
    return all(psd([[b[i+j+shift] for j in range(size)] for i in range(size)])
               for size, shift in [(r+1, 0), (r+(d%2), 1)])


def tensor(a, labels):
    return prod(a[k][i] for k, i in enumerate(sorted(labels)))


def pair(a, i, j):
    d = len(a)
    return [prod(a[k][i if k<n else j] for k in range(d)) for n in range(d+1)]


def global_psd(a):
    """Full multivariate square/localizing tests, not just two-cell restrictions."""
    d, m = len(a), len(a[0])
    if d % 2:
        basis = list(combinations_with_replacement(range(m), d//2))
        suffixes = [(i,) for i in range(m)]
        for suffix in suffixes:
            check('global_odd_localizers_exact', psd([[tensor(a, x+y+suffix) for y in basis] for x in basis]))
    else:
        basis = list(combinations_with_replacement(range(m), d//2))
        check('global_even_square_exact', psd([[tensor(a, x+y) for y in basis] for x in basis]))
        basis = list(combinations_with_replacement(range(m), d//2-1))
        for i, j in combinations_with_replacement(range(m), 2):
            check('global_even_localizers_exact', psd([[tensor(a, x+y+(i,j)) for y in basis] for x in basis]))


def binary_attacks():
    for d in range(2, 9):
        for _ in range(120):
            b = [F(rng.randint(-1, 15), rng.randint(1, 5)) for n in range(d+1)]
            check('independent_compact_vs_homogeneous_exact', compact_test(b) == direct_test(b))
        for p in [F(0), F(1), F(1, 7), F(3, 5)]:
            b = [p**n*(1-p)**(d-n) for n in range(d+1)]
            check('rank_one_axes_and_interior_exact', compact_test(b))
        b = [F(1)]*(d+1)
        b[-1] += 7  # (1,1) plus axis: singular moment trap
        check('axis_top_moment_escape_exact', compact_test(b))
        # Ordinary finite Stieltjes moment representation is impossible:
        # E(R-1)^2=0 fixes R=1, but the last moment is 8.
        if d >= 3:
            check('ordinary_stieltjes_trap_exact', b[0]-2*b[1]+b[2] == 0)
    for a in [[[0,1],[1,0]], [[0,0],[0,0]], [[1,2],[2,1]], [[1,1],[1,1]]]:
        expected = a in [[[0,0],[0,0]], [[1,1],[1,1]]]
        check('psd_mutation_controls_exact', psd(a) == expected)


def make_grid(d, m, mode):
    a = [[F(1) for i in range(m)] for k in range(d)]
    boundaries = []
    for j in range(m-1):
        if mode == 'rank_one':
            atoms = [(F(rng.randint(1,5), 7), F(1))]
        elif mode == 'axes':
            atoms = [(F(0), F(2)), (F(1), F(3)), (F(2,5), F(1))]
        else:
            atoms = [(F(rng.randint(1,6), 7), F(rng.randint(1,4))) for _ in range(3)]
        moments = [sum(w*p**n*(1-p)**(d-n) for p,w in atoms) for n in range(d+1)]
        boundaries.append([(p,w/moments[0]) for p,w in atoms])
        ratios = [moments[k+1]/moments[k] for k in range(d)]
        # Store ratios first; recursively fill all columns after all boundaries exist.
        for k in range(d):
            a[k][j] = ratios[k]
    for j in reversed(range(m-1)):
        for k in range(d):
            a[k][j] *= a[k][j+1]
    return a, boundaries


def grid_attacks():
    for d,m in [(4,4),(4,5),(5,4),(5,5),(6,4),(6,5)]:
        for mode in ['rank_one', 'axes', 'random']:
            a,boundaries = make_grid(d,m,mode)
            lengths = [F(rng.randint(1,6), rng.randint(1,7)) for i in range(m)]
            components = []
            for atoms in product(*boundaries):
                weight = prod(w for p,w in atoms)
                q = [prod(p if i<=j else 1-p for j,(p,w) in enumerate(atoms)) for i in range(m)]
                mass = sum(v*l for v,l in zip(q,lengths))
                components.append((weight,q,mass))
                check('component_nonnegative_finite_exact', weight >= 0 and mass >= 0 and all(v>=0 for v in q))
                if mass == 0:
                    stats['zero_mass_components'] += 1
            occupancy = list(combinations_with_replacement(range(m), d))
            z = F(0)
            for labels in occupancy:
                multiplicities = Counter(labels)
                volume = prod(lengths[i]**n for i,n in multiplicities.items())
                mult = factorial(d)//prod(factorial(n) for n in multiplicities.values())
                target = tensor(a, labels)
                reconstructed = sum(w*prod(q[i] for i in labels) for w,q,mass in components)
                check('all_occupancy_kernel_reconstructions_exact', reconstructed == target)
                z += mult*target*volume
                stats['labelled_tuples_covered'] += mult
            z2 = sum(w*mass**d for w,q,mass in components)
            check('independent_multinomial_normalization_exact', z == z2 and z > 0)
            tilted = [(w*mass**d/z, [q[i]*lengths[i]/mass for i in range(m)])
                      for w,q,mass in components if mass]
            check('iid_weights_probability_exact', sum(w for w,p in tilted)==1 and all(w>=0 for w,p in tilted))
            for w,p in tilted:
                check('iid_component_probability_exact', sum(p)==1 and all(v>=0 for v in p))
            for labels in occupancy:
                actual = sum(w*prod(p[i] for i in labels) for w,p in tilted)
                target = tensor(a, labels)*prod(lengths[i] for i in labels)/z
                check('normalized_iid_reconstructions_exact', actual == target)
            for i,j in combinations(range(m),2):
                check('nonconsecutive_pair_constraints_exact', compact_test(pair(a,i,j)))
            if mode == 'axes':
                check('opposing_axis_zero_mass_detected_exact', any(mass==0 for w,q,mass in components))
            stats['constructed_multicell_models'] += 1
    # Additional tensors generated without any binary decomposition supplied.
    # Logconvex ratios alone must sometimes fail, but full passing tests must
    # force all global matrices, including three-cell mixed entries, to pass.
    for d in [4,5,6]:
        accepted = rejected = 0
        for trial in range(35):
            a = [[F(1) for _ in range(3)] for k in range(d)]
            for j in [1,0]:
                # Include geometric positive controls; unrestricted sorted
                # integers can all fail in higher degrees (coverage issue).
                ratios = ([2**(k+j) for k in range(d)] if trial == 0 else
                          sorted(rng.sample(range(1,40), d)))
                for k in range(d):
                    a[k][j] = a[k][j+1]*ratios[k]
            passes = all(compact_test(pair(a,i,j)) for i,j in combinations(range(3),2))
            stats['arbitrary_logconvex_multicell_models'] += 1
            if passes:
                accepted += 1
                global_psd(a)
            else:
                rejected += 1
        check('arbitrary_family_has_both_outcomes_exact', accepted>0 and rejected>0)
        stats[f'arbitrary_d{d}_accepted'] = accepted
        stats[f'arbitrary_d{d}_rejected'] = rejected


def support_attacks():
    # Exhaust every zero/nonzero pattern in dimensions 2--4, then fresh random
    # d=5,6 patterns. Zero normalization is explicitly not a density.
    for d in [2,3,4,5,6]:
        masks = range(1 << (3*d)) if d<=4 else [rng.getrandbits(3*d) for _ in range(600)]
        occupancy = list(combinations_with_replacement(range(3),d))
        for mask in masks:
            a = [[(mask>>(3*k+i))&1 for i in range(3)] for k in range(d)]
            values = [tensor(a,labels) for labels in occupancy]
            stats['support_patterns_examined'] += 1
            if not any(values):
                stats['zero_normalization_patterns'] += 1
                continue
            common = [all(a[k][i] for k in range(d)) for i in range(3)]
            compatible = all(v==0 or all(common[i] for i in labels) for labels,v in zip(occupancy,values))
            if compatible:
                # Explicit uniform iid law on common unit cells is the answer.
                check('zero_support_explicit_iid_exact', all(v==prod(int(common[i]) for i in labels)
                      for labels,v in zip(occupancy,values)))
                stats['support_compatible_patterns'] += 1
            else:
                # Find a cell with positive one-coordinate mass but zero d-fold
                # mass. E Q(A)^d=0 forces E Q(A)=0, an exact contradiction.
                bad = [i for i in range(3) if not common[i] and any(v and i in lab for lab,v in zip(occupancy,values))]
                check('zero_support_jensen_obstruction_exact', bool(bad) and all(tensor(a,(i,)*d)==0 for i in bad))
                stats['support_incompatible_patterns'] += 1
    # Surplus g1 support to the RIGHT is unused: common supports need not coincide.
    for d in [4,5,6]:
        a = [[1,1]] + [[1,0] for k in range(d-1)]
        check('unequal_factor_supports_can_be_harmless_exact', all(tensor(a,lab)==int(all(i==0 for i in lab))
              for lab in product(range(2),repeat=d)))
    # Dense countable null modifications invalidate pointwise tests, harmless a.e.
    for d in [4,5,6]:
        a = [[F(100),F(1)]] + [[F(1),F(1)] for _ in range(d-1)]
        check('null_point_pair_may_fail_exact', not compact_test(pair(a,0,1)))
    # Smith--Volterra stages: limiting support has positive measure and empty interior.
    for n in [1,2,5,10,30]:
        removed = sum(F(2**(k-1),4**k) for k in range(1,n+1))
        length = 1-removed
        check('fat_cantor_stage_measure_exact', length == F(1,2)+F(1,2**(n+1)))
        for d in [4,5,6]:
            check('fat_cantor_iid_total_variation_exact', 0 <= 1-(F(1,2)/length)**d <= d/F(2**n))


def tail_and_unbounded_attacks():
    # h(x)=1/[2(1+x)^(3/2)] on (0,infinity) has infinite mean.
    # f=product h * [1 + sum c_j 1_{max x < R_j}], R_j=N_j^2-1.
    # This has an independently explicit mixture of truncated Pareto iid laws.
    cutoffs = [F(1,2),F(4,5),F(9,10),F(1)]  # base CDF masses, last cutoff infinity
    coeffs = [F(3),F(2,7),F(9,4),F(1)]
    for d in [4,5,6]:
        z = sum(c*r**d for c,r in zip(coeffs,cutoffs))
        previous = F(0)
        for n in [2,3,5,10,100,10000]:
            u = 1-F(1,n)
            mass = sum(c*min(r,u)**d for c,r in zip(coeffs,cutoffs))/z
            weights = [c*min(r,u)**d/(mass*z) for c,r in zip(coeffs,cutoffs)]
            check('heavy_tail_truncation_probability_exact', previous<=mass<=1 and sum(weights)==1)
            check('heavy_tail_no_escape_exact', 1-mass <= sum(coeffs)*d/F(n)/z)
            if n>=10:
                check('heavy_tail_sharp_missing_mass_exact', 1-mass == (1-u**d)/z)
            previous = mass
            stats['heavy_tail_truncations'] += 1
        # Finite factors unbounded near zero: h(x)=1/(2sqrt(x)) on (0,1).
        # At x=u^2, h is rational and diverges as u decreases to zero.
        for n in [10,100,10000]:
            eps = F(1,n)
            partial = [max(F(0),min(r,1-eps)-eps) for r in cutoffs]
            mass = sum(c*p**d for c,p in zip(coeffs,partial))/z
            check('unbounded_factor_l1_truncation_exact', 0<mass<=1 and 1-mass<=sum(coeffs)*2*d*eps/z)
            for u in [eps,F(1,2),1-eps]:
                x = u*u
                h = 1/(2*u)
                check('unbounded_factor_finite_at_interior_exact', x>0 and h>0)
            stats['unbounded_factor_truncations'] += 1

    # Push a genuinely multi-rank, four-cell model through two increasing maps.
    # In the last Pareto cell Lebesgue length is infinite, although base mass
    # is finite. Direct integration uses du=h(x)dx, not finite-cell lengths in x.
    for d in [4,5,6]:
        a, boundaries = make_grid(d,4,'axes')
        edges = [F(0),F(1,5),F(1,2),F(9,10),F(1)]
        lengths = [edges[i+1]-edges[i] for i in range(4)]
        raw = []
        for atoms in product(*boundaries):
            q = [prod(p if i<=j else 1-p for j,(p,w) in enumerate(atoms)) for i in range(4)]
            raw.append((prod(w for p,w in atoms),q))
        z = sum(w*sum(l*v for l,v in zip(lengths,q))**d for w,q in raw)
        for labels in combinations_with_replacement(range(4),d):
            target = tensor(a,labels)*prod(lengths[i] for i in labels)/z
            actual = F(0)
            for w,q in raw:
                mass = sum(l*v for l,v in zip(lengths,q))
                if mass:
                    actual += w*mass**d/z*prod(lengths[i]*q[i]/mass for i in labels)
            check('transformed_multirank_integrated_iid_exact', actual==target)
        points = [F(1,10000),F(1,10),F(3,10),F(3,4),F(19,20),F(9999,10000)]
        for kind in ['pareto','singular_zero']:
            values = []
            for u in points:
                cell = next(i for i in range(4) if edges[i]<u<edges[i+1])
                h = (1-u)**3/2 if kind=='pareto' else 1/(2*u)
                x = (1-u)**(-2)-1 if kind=='pareto' else u*u
                values.append([h*a[k][cell] for k in range(d)])
                check('transformed_factor_finite_exact', x>0 and all(v>0 for v in values[-1]))
            for i,j in combinations(range(len(points)),2):
                b = [prod(values[i][k] if k<n else values[j][k] for k in range(d)) for n in range(d+1)]
                check('transformed_multirank_pair_exact', compact_test(b))
            stats['transformed_multirank_models'] += 1


def smooth_and_threshold_attacks():
    t = sy.symbols('t')
    h = sy.Matrix([[1,1,2],[1,2,5],[2,5,t]])
    check('quartic_schur_exact', sy.expand(h.det())==t-13)
    check('quartic_witness_exact', (sy.Matrix([1,-3,1]).T*h*sy.Matrix([1,-3,1]))[0]==t-13)
    for t0 in [F(25,2),F(63,5),F(12999,1000),F(13),F(13001,1000),F(50)]:
        b = [F(1),F(1),F(2),F(5),t0]
        check('quartic_threshold_both_sides_exact', compact_test(b)==(t0>=13))
        check('quartic_ratio_threshold_exact', all(b[n]*b[n+2]>=b[n+1]**2 for n in range(3))==(t0>=F(25,2)))
    check('negative_normalized_square_exact', (F(63,5)-13)/(F(63,5)+37)==F(-1,124))
    z = F(10,11)
    b = [F(1),z**4,z**7,z**8,z**8]
    check('smooth_4310_direct_pair_exact', not compact_test(b))
    det = sy.Matrix([[b[i+j] for j in range(3)] for i in range(3)]).det()
    check('smooth_4310_factorization_exact', det == -z**15*(z-1)**2*(z*z+z-1)*(z*z+z+1))
    mp.mp.dps = 100
    for d in range(2,9):
        for mode in ['zero','left_axis','right_axis','interior','varying']:
            # Delta(s) = sum w(s) p^k (1-p)^(d-2-k), w(s)>=0.
            p = F(1,3)
            if mode=='left_axis': p=F(0)
            if mode=='right_axis': p=F(1)
            x,y = F(1,5),F(4,5)
            scale = F(0) if mode=='zero' else y-x
            if mode=='varying': scale = y-x+(y**3-x**3)/3
            gaps = [scale*p**k*(1-p)**(d-2-k) for k in range(d-1)]
            integrated_slopes = [sum(gaps[k:]) for k in range(d-1)]+[F(0)]
            c = [F(0)]+[-sum(integrated_slopes[:n]) for n in range(1,d+1)]
            for size,shift in [(d//2+1,0),(d//2+d%2,1)]:
                if size==0: continue
                # Random zero-sum vectors verify the tangent sign and indexing.
                v = [rng.randint(-3,3) for _ in range(size-1)]
                zz = ([v[0]]+[v[i]-v[i-1] for i in range(1,size-1)]+[-v[-1]]) if v else [0]
                lhs = sum(zz[i]*zz[j]*c[i+j+shift] for i in range(size) for j in range(size))
                rhs = sum(v[i]*v[j]*gaps[i+j+shift] for i in range(size-1) for j in range(size-1))
                check('smooth_tangent_sign_parity_exact', lhs==rhs and lhs>=0)
                mat = mp.matrix([[mp.exp(mp.mpf(c[i+j+shift].numerator)/c[i+j+shift].denominator)
                                  for j in range(size)] for i in range(size)])
                eigenvalues = mp.eigsy(mat,eigvals_only=True)
                check('smooth_boundary_and_varying_numeric_100digits', min(eigenvalues)>=-mp.mpf('1e-90'))


def main():
    print('Independent audit for order-statistic product extendibility; seed', SEED, flush=True)
    for fn in [binary_attacks,grid_attacks,support_attacks,tail_and_unbounded_attacks,smooth_and_threshold_attacks]:
        fn()
        print(fn.__name__+': PASS; cumulative checks='+str(sum(counts.values())),flush=True)
    exact = sum(v for k,v in counts.items() if not k.endswith('numeric_100digits'))
    numeric = sum(v for k,v in counts.items() if k.endswith('numeric_100digits'))
    print(json.dumps({'result':'PASS','seed':SEED,'checks':sum(counts.values()),'exact_checks':exact,
                      'high_precision_numeric_checks':numeric,'checks_by_category':dict(sorted(counts.items())),
                      'model_statistics':dict(sorted(stats.items())),
                      'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      'limitations':'Finite checks support but do not prove the measurable theorem; no priority certification.'},indent=2))

if __name__=='__main__':
    main()
