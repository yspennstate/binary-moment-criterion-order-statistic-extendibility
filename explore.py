#!/usr/bin/env python3
"""Reproducible checks for order-statistic product extendibility. Exact unless explicitly marked floating point."""
from __future__ import annotations

import itertools as it
import json
import math
from fractions import Fraction as F
from pathlib import Path
import random
import sympy as sp
import numpy as np

ROOT = Path(__file__).resolve().parent
RNG = random.Random(132489)
COUNTS: dict[str, int] = {}
RESULTS: dict = {"seed": 132489, "failures": []}


def check(label, condition):
    COUNTS[label] = COUNTS.get(label, 0) + 1
    if not bool(condition):
        RESULTS["failures"].append(label)
        raise AssertionError(label)


def matrices(b):
    d = len(b) - 1
    if d == 0:
        return [sp.Matrix([[b[0]]])]
    r = d // 2
    return [sp.Matrix(r + 1, r + 1, lambda i, j: b[i+j]),
            sp.Matrix(r if d % 2 == 0 else r + 1,
                      r if d % 2 == 0 else r + 1,
                      lambda i, j: b[i+j+1])]


def psd_exact(M):
    # All principal minors, including non-leading ones: singular cases matter.
    for size in range(1, M.rows + 1):
        for inds in it.combinations(range(M.rows), size):
            if M.extract(inds, inds).det() < 0:
                return False
    return True


def cone_exact(b):
    return all(psd_exact(M) for M in matrices(b))


def hausdorff_matrices(b):
    d = len(b) - 1
    m = [sum(sp.binomial(d-k, n-k)*b[n] for n in range(k, d+1))
         for k in range(d+1)]
    r = d // 2
    if d % 2 == 0:
        return [sp.Matrix(r+1, r+1, lambda i,j:m[i+j]),
                sp.Matrix(r, r, lambda i,j:m[i+j+1]-m[i+j+2])]
    return [sp.Matrix(r+1, r+1, lambda i,j:m[i+j+1]),
            sp.Matrix(r+1, r+1, lambda i,j:m[i+j]-m[i+j+1])]


def binary_tests():
    for d in range(2, 9):
        for trial in range(18):
            # Include axes, the zero vector, and interior atoms.
            atoms = [(RNG.randrange(0, 4), RNG.randrange(0, 4),
                      sp.Rational(RNG.randrange(1, 5), 7)) for _ in range(3)]
            b = [sum(w*u**n*v**(d-n) for u,v,w in atoms) for n in range(d+1)]
            check("generated_binary_mixtures_exact", cone_exact(b))
            check("generated_Hausdorff_exact",
                  all(psd_exact(M) for M in hausdorff_matrices(b)))
        for trial in range(30):
            b = list(map(sp.Integer, [RNG.randrange(0, 12) for _ in range(d+1)]))
            check("arbitrary_binary_Hausdorff_equivalence_exact",
                  cone_exact(b) == all(psd_exact(M) for M in hausdorff_matrices(b)))
    for d in (2, 3):
        for trial in range(80):
            b = [sp.Integer(RNG.randrange(1, 15)) for _ in range(d+1)]
            logconvex = all(b[n]*b[n+2] >= b[n+1]**2 for n in range(d-1))
            check("small_dimensions_exact", cone_exact(b) == logconvex)
    # This valid cubic has no ordinary R with these four moments.
    b = [sp.Integer(x) for x in [1, 1, 1, 2]]
    check("singular_axis_atom_cubic", cone_exact(b))
    atoms = [(1,1,1), (1,0,1)]
    check("singular_axis_atom_reconstruction",
          all(sum(w*u**n*v**(3-n) for u,v,w in atoms) == b[n] for n in range(4)))
    for d in range(2, 9):
        for axis in (0, d):
            check("pure_axis_vectors", cone_exact([int(n == axis) for n in range(d+1)]))
    RESULTS["binary_cases"] = {"dimensions": [2,3,4,5,6,7,8],
                                "ordinary_moment_trap": [1,1,1,2]}


def threshold_tests():
    t = sp.symbols("t", real=True)
    b = [sp.Integer(1), sp.Integer(1), sp.Integer(2), sp.Integer(5), t]
    H,K = matrices(b)
    check("threshold_determinant", sp.expand(H.det()) == t-13)
    check("threshold_shift_determinant", K.det() == 1)
    A = H[:2,:2]
    check("threshold_schur_complement", (H[2,2]-(H[2,:2]*A.inv()*H[:2,2])[0]).expand() == t-13)
    Z = sum(sp.binomial(4,n)*b[n] for n in range(5))
    check("threshold_normalization", Z == t+37)
    c = sp.Matrix([1,-3,1])
    check("threshold_polynomial_witness", sp.expand((c.T*H*c)[0]) == t-13)
    t0 = sp.Rational(63,5)
    check("counterexample_exact_witness", sp.cancel((t-13)/Z).subs(t,t0) == -sp.Rational(1,124))
    check("counterexample_exact_determinant", H.det().subs(t,t0) == -sp.Rational(2,5))
    for value in [sp.Rational(1,2), 4, sp.Rational(25,2), t0, 13, 14, 50]:
        bb = [x.subs(t,value) for x in b]
        check("threshold_sides_exact", cone_exact(bb) == (value >= 13))
        ratios = [sp.Rational(1,2),sp.Rational(4,5),sp.Rational(25,2)/value]
        check("monotonicity_threshold_exact", all(x <= 1 for x in ratios) == (value >= sp.Rational(25,2)))
    root = sp.sqrt(5)
    rs = [(3-root)/2, (3+root)/2]
    ws = [(root+1)/(2*root), (root-1)/(2*root)]
    for n,target in enumerate([1,1,2,5,13]):
        check("threshold_atoms_moments", sp.simplify(sum(w*r**n for w,r in zip(ws,rs))) == target)
    for value in [13,sp.Rational(131,10),20]:
        value = sp.sympify(value)
        weights = [sp.simplify(w*(r+1)**4/(value+37)) for w,r in zip(ws,rs)]
        weights.append((value-13)/(value+37))
        check("threshold_iid_weights_sum", sp.simplify(sum(weights)) == 1)
        check("threshold_iid_weights_nonnegative", all(x >= 0 for x in weights))
        for n in range(5):
            actual = sum(w*(r/(r+1))**n*(1/(r+1))**(4-n)
                         for w,r in zip(weights[:2],rs)) + (weights[2] if n == 4 else 0)
            target = [1,1,2,5,value][n]/(value+37)
            check("threshold_iid_reconstruction", sp.simplify(actual-target) == 0)
    RESULTS["quartic_threshold"] = {"extendibility": "t >= 13", "ratio_monotonicity": "t >= 25/2",
         "normalizing_constant": "t+37", "counterexample_t": "63/5",
         "counterexample_H_determinant": "-2/5", "normalized_witness": "-1/124"}


def finite_grid_tests():
    total_tuples = 0
    for d,m in [(2,4),(3,4),(4,3),(4,4),(5,3),(6,3)]:
        boundaries = []
        Bs = []
        for j in range(m-1):
            # Axes test zero mass outcomes, normalization, and no ratio U/V division.
            uv = [(F(1),F(1),F(1,2)),
                  (F(RNG.randrange(1,4)),F(0),F(1,4)),
                  (F(0),F(RNG.randrange(1,4)),F(1,4))]
            b0 = sum(w*v**d for u,v,w in uv)
            measure = [(u,v,w/b0) for u,v,w in uv]
            B = [sum(w*u**n*v**(d-n) for u,v,w in measure) for n in range(d+1)]
            check("grid_boundary_B0", B[0] == 1)
            check("grid_boundary_binary_exact", cone_exact([sp.Rational(x.numerator,x.denominator) for x in B]))
            boundaries.append(measure)
            Bs.append(B)
        a = [[F(1) for i in range(m)] for k in range(d)]
        for j in reversed(range(m-1)):
            for k in range(d):
                a[k][j] = a[k][j+1]*Bs[j][k+1]/Bs[j][k]
        mixture = []
        for outcome in it.product(*boundaries):
            weight = math.prod(atom[2] for atom in outcome)
            q = [math.prod(outcome[j][0] if i <= j else outcome[j][1]
                           for j in range(m-1)) for i in range(m)]
            mixture.append((q,weight))
        lengths = [F(i+1,i+2) for i in range(m)]
        norm1 = F(0)
        for labels in it.product(range(m), repeat=d):
            target = math.prod(a[k][i] for k,i in enumerate(sorted(labels)))
            actual = sum(weight*math.prod(q[i] for i in labels) for q,weight in mixture)
            check("grid_every_tuple_exact", actual == target)
            norm1 += target*math.prod(lengths[i] for i in labels)
            total_tuples += 1
        norm2 = sum(weight*sum(l*qv for l,qv in zip(lengths,q))**d for q,weight in mixture)
        check("grid_mass_tilt_normalization", norm1 == norm2)
        check("grid_component_bound", len(mixture) <= (d+1)**(m-1))
        check("grid_iid_tilt_weights_sum", sum(weight*sum(l*qv for l,qv in zip(lengths,q))**d/norm1
                                              for q,weight in mixture) == 1)
        if m >= 3:
            check("grid_zero_mass_outcomes_present", any(all(qv == 0 for qv in q) for q,weight in mixture))
            check("grid_zero_mass_outcomes_zero_tilt", all(weight*sum(l*qv for l,qv in zip(lengths,q))**d == 0
                  for q,weight in mixture if all(qv == 0 for qv in q)))
        # Non-adjacent pairs must also pass, an independent consequence of gluing.
        for i,j in it.combinations(range(m),2):
            b = [math.prod(a[k][i] if k < n else a[k][j] for k in range(d)) for n in range(d+1)]
            check("grid_nonadjacent_binary_exact", cone_exact([sp.Rational(x.numerator,x.denominator) for x in b]))
    RESULTS["grid_tuples_verified_exact"] = total_tuples


def differential_tests():
    # Symbolically verify compression onto the zero-sum subspace in every parity.
    for d in range(2,11):
        a = sp.symbols(f"a0:{d}")
        c = [sp.Integer(0)] + [-sum(a[:n]) for n in range(1,d+1)]
        delta = [a[k]-a[k+1] for k in range(d-1)]
        compressed = []
        for C in matrices(c):
            if C.rows <= 1:
                continue
            D = sp.zeros(C.rows,C.rows-1)
            for j in range(C.rows-1):
                D[j,j] = 1
                D[j+1,j] = -1
            compressed.append(sp.simplify(D.T*C*D))
        expected = matrices(delta)
        check("differential_compression_identity", compressed == expected)
    min_eig = 1.0
    for d in range(2,9):
        for trial in range(15):
            # Gaps are binary moments of degree d-2, guaranteeing the differential criterion.
            atoms = [(RNG.random()+0.3,RNG.random()+0.3,RNG.random()+0.2) for _ in range(3)]
            delta = [sum(w*u**n*v**(d-2-n) for u,v,w in atoms) for n in range(d-1)]
            a = np.array([sum(delta[k:]) for k in range(d-1)]+[0.0])
            h = RNG.random()*0.25+0.01
            b = np.exp(-h*np.array([0.0]+[sum(a[:n]) for n in range(1,d+1)]))
            for M in matrices(b):
                eig = np.linalg.eigvalsh(np.array(M,dtype=float))
                min_eig = min(min_eig,float(eig[0]))
                check("differential_sufficiency_numeric", eig[0] >= -1e-11)
    z = sp.symbols("z")
    b = [1,z**4,z**7,z**8,z**8]
    det = sp.factor(matrices(b)[0].det())
    target = -z**15*(z-1)**2*(z**2+z-1)*(z**2+z+1)
    check("smooth_counterexample_factorization", sp.expand(det-target) == 0)
    exact = det.subs(z,sp.Rational(10,11))
    check("smooth_counterexample_negative", exact < 0)
    check("smooth_counterexample_gaps", sp.Matrix([[1,2],[2,1]]).det() == -3)
    RESULTS["smooth_counterexample"] = {"log_derivatives": [4,3,1,0], "gaps": [1,2,1],
       "pair_spacing": "log(11/10)", "normalized_binary_H_determinant": str(exact)}
    RESULTS["differential_numeric_min_eigenvalue"] = min_eig


def support_and_integrals():
    # Exactly one coordinate in each of three unit cells; 3! labeled boxes.
    permutations = list(it.permutations(range(3)))
    check("disjoint_support_normalization", len(permutations)*F(1,6) == 1)
    for k in range(3):
        check("disjoint_support_no_all_in_one_cell", all(labels != (k,k,k) for labels in permutations))
    x,y,z = sp.symbols("x y z", nonnegative=True)
    mass = 6*sp.integrate(sp.integrate(sp.integrate(x**2*y,(x,0,y)),(y,0,z)),(z,0,1))
    check("smooth_cubic_normalization", mass == sp.Rational(1,15))
    for i,j in it.combinations(range(1,11),2):
        xx,yy = sp.Rational(i,11),sp.Rational(j,11)
        gx,gy = [xx**2,xx,1],[yy**2,yy,1]
        b = [math.prod(gx[k] if k < n else gy[k] for k in range(3)) for n in range(4)]
        check("smooth_cubic_pair_tests_exact", cone_exact(b))
    RESULTS["smooth_cubic_density"] = "15 * min(x)^2 * median(x) on (0,1)^3"


def main():
    try:
        binary_tests()
        threshold_tests()
        finite_grid_tests()
        differential_tests()
        support_and_integrals()
    except Exception as exc:
        if not RESULTS["failures"]:
            RESULTS["failures"].append(f"{type(exc).__name__}: {exc}")
        raise
    finally:
        RESULTS["checks_by_category"] = COUNTS
        RESULTS["total_assertions"] = sum(COUNTS.values())
        RESULTS["result"] = "PASS" if not RESULTS["failures"] else "FAIL"
        (ROOT/"checks.json").write_text(json.dumps(RESULTS,indent=2)+"\n")
        print(json.dumps(RESULTS,indent=2))


if __name__ == "__main__":
    main()
