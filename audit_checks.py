#!/usr/bin/env python3
"""Independent consequence checks. Does not import explore.py or its cone code.

This is a separate implementation, not an independent human/agent review.
"""
import itertools
import json
import math
import random
from fractions import Fraction as Q
from pathlib import Path

rng = random.Random(489132)
counts = {}


def require(name, condition):
    counts[name] = counts.get(name,0) + 1
    if not condition:
        raise AssertionError(name)


def psd_schur(matrix):
    # Rational Schur elimination, with exact handling of zero pivots.
    A = [list(map(Q,row)) for row in matrix]
    while A:
        pivot = A[0][0]
        if pivot < 0:
            return False
        if pivot == 0:
            if any(A[0][j] != 0 for j in range(1,len(A))):
                return False
            A = [row[1:] for row in A[1:]]
        else:
            A = [[A[i][j]-A[i][0]*A[0][j]/pivot for j in range(1,len(A))]
                 for i in range(1,len(A))]
    return True


def value(factors, labels):
    return math.prod(factors[k][i] for k,i in enumerate(sorted(labels)))


def cubic_tests():
    # Arbitrary monotone ratios, with no binary moment decomposition supplied.
    for cells in (3,4,5):
        for trial in range(35):
            ratios = [sorted(Q(rng.randrange(1,30),rng.randrange(1,8))
                             for i in range(cells)) for k in range(2)]
            base = [Q(rng.randrange(1,8),rng.randrange(1,8)) for i in range(cells)]
            factors = [[ratios[0][i]*ratios[1][i]*base[i] for i in range(cells)],
                       [ratios[1][i]*base[i] for i in range(cells)],base]
            for fixed in range(cells):
                M = [[value(factors,(i,j,fixed)) for j in range(cells)] for i in range(cells)]
                require('cubic_global_localizing_PSD_exact',psd_schur(M))


def higher_tests():
    for d in (4,5,6):
        cells = 3
        degree = d//2
        labels = list(itertools.combinations_with_replacement(range(cells),degree))
        for trial in range(25):
            factors = [[Q(1) for i in range(cells)] for k in range(d)]
            for j in reversed(range(cells-1)):
                atoms = [(Q(1),Q(1),Q(1))]
                atoms += [(Q(rng.randrange(0,4)),Q(rng.randrange(0,4)),Q(rng.randrange(1,5))) for _ in range(3)]
                b = [sum(w*u**n*v**(d-n) for u,v,w in atoms) for n in range(d+1)]
                for k in range(d):
                    factors[k][j] = factors[k][j+1]*b[k+1]/b[k]
            suffixes = [()] if d%2 == 0 else [(k,) for k in range(cells)]
            for suffix in suffixes:
                M = [[value(factors,i+j+suffix) for j in labels] for i in labels]
                require('higher_global_moment_PSD_exact',psd_schur(M))


def adversarial_tests():
    require('reject_hidden_negative_eigenvalue',not psd_schur([[1,2],[2,1]]))
    require('accept_singular_boundary',psd_schur([[1,1],[1,1]]))
    require('reject_zero_pivot_nonzero_row',not psd_schur([[0,1],[1,1]]))
    require('accept_zero_matrix',psd_schur([[0,0],[0,0]]))
    # Independent exact quartic square witness by multiplying polynomial coefficients.
    c = [Q(1),Q(-3),Q(1)]
    coefficients = [sum(c[i]*c[j] for i in range(3) for j in range(3) if i+j == n)
                    for n in range(5)]
    b = list(map(Q,[1,1,2,5]))+[Q(63,5)]
    witness = sum(a*x for a,x in zip(coefficients,b))
    require('quartic_square_witness_exact',witness == Q(-2,5))
    require('quartic_normalized_witness_exact',witness/sum(math.comb(4,n)*b[n] for n in range(5)) == Q(-1,124))
    # Smooth exponential model with rank slopes 4,3,1,0.
    z = Q(10,11)
    b = [Q(1),z**4,z**7,z**8,z**8]
    require('smooth_pair_rejected_exact',not psd_schur([[b[i+j] for j in range(3)] for i in range(3)]))


def main():
    cubic_tests()
    higher_tests()
    adversarial_tests()
    result = {'result':'PASS','seed':489132,'assertions':sum(counts.values()),
              'checks_by_category':counts,
              'scope':'Separate implementation of consequence checks; no external reviewer.'}
    Path(__file__).with_name('audit_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
