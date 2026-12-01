#!/usr/bin/env python3
"""Run all verification suites and generate the three vector PDF figures.

Dependencies: numpy, sympy, mpmath, matplotlib, pypdf.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np
from pypdf import PdfReader
import sympy as sp

ROOT = Path(__file__).resolve().parent
FIG = ROOT / 'figures'
BLUE, TEAL, RED, GRAY = '#285D8F', '#237C69', '#AE443B', '#54616B'
plt.rcParams.update({
    'font.family': 'DejaVu Serif', 'mathtext.fontset': 'dejavuserif',
    'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'pdf.compression': 9,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': .65, 'lines.linewidth': 1.6,
    'savefig.transparent': False,
})


def run_suites():
    subprocess.run([sys.executable, str(ROOT / 'explore.py')], cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(ROOT / 'audit_checks.py')], cwd=ROOT, check=True)
    proc = subprocess.run([sys.executable, str(ROOT / 'independent_audit.py')], cwd=ROOT,
                          capture_output=True, text=True, check=True)
    a = json.loads((ROOT / 'checks.json').read_text(encoding='utf-8'))
    b = json.loads((ROOT / 'audit_checks.json').read_text(encoding='utf-8'))
    txt = proc.stdout
    c = json.loads(txt[txt.index('{'):])
    assert a['result'] == b['result'] == c['result'] == 'PASS'
    exact_a = a['total_assertions'] - a['checks_by_category']['differential_sufficiency_numeric']
    summary = {
        'author_main': {'exact': exact_a, 'numeric': 210, 'total': a['total_assertions']},
        'author_separate': {'exact': b['assertions'], 'numeric': 0, 'total': b['assertions']},
        'referee': {'exact': c['exact_checks'], 'numeric': c['high_precision_numeric_checks'],
                    'total': c['checks']},
        'exact_total': exact_a + b['assertions'] + c['exact_checks'],
        'numeric_total': 210 + c['high_precision_numeric_checks'],
        'total': a['total_assertions'] + b['assertions'] + c['checks'],
    }
    return a, b, c, summary


def gluing_data():
    module = runpy.run_path(str(ROOT / 'independent_audit.py'))
    env = module['grid_attacks'].__globals__
    original = env['check']
    models = []

    def record(category, statement):
        original(category, statement)
        if category == 'independent_multinomial_normalization_exact':
            local = sys._getframe(1).f_locals
            d, m = local['d'], local['m']
            models.append({
                'd': d, 'cells': m, 'mode': local['mode'],
                'occupancy_classes': len(local['occupancy']),
                'labelled_tuples': m ** d,
                'components': len(local['components']),
                'zero_mass_components': sum(mass == 0 for w, q, mass in local['components']),
                'normalization': str(local['z']),
                'normalization_residual': str(local['z'] - local['z2']),
            })

    env['check'] = record
    env['binary_attacks']()
    env['grid_attacks']()
    assert len(models) == 18
    assert sum(x['occupancy_classes'] for x in models) == 1743
    assert sum(x['labelled_tuples'] for x in models) == 74253
    assert sum(x['zero_mass_components'] for x in models) == 120
    assert all(x['normalization_residual'] == '0' for x in models)
    return models


def finish(fig, filename):
    fig.savefig(FIG / filename, format='pdf', metadata={
        'Title': filename.removesuffix('.pdf'),
        'Author': 'Yitzchak Shmalo',
        'Subject': 'Computed data for order-statistic product extendibility; vector paths and embedded fonts',
        'CreationDate': None, 'ModDate': None,
    })
    plt.close(fig)
    page = PdfReader(FIG / filename).pages[0]
    assert len(list(page.images)) == 0, filename
    assert '/Font' in page['/Resources'], filename


def figure1():
    t = sp.symbols('t')
    H = sp.Matrix([[1, 1, 2], [1, 2, 5], [2, 5, t]])
    v = sp.Matrix([1, -3, 1])
    assert H.det() == t - 13 and (v.T * H * v)[0] == t - 13
    assert ((t - 13) / (t + 37)).subs(t, sp.Rational(63, 5)) == -sp.Rational(1, 124)
    ts = sorted(set(np.linspace(12, 14, 401)) | {12.5, 12.6, 13.0})
    data = [(x, x - 13, *np.linalg.eigvalsh(np.array(H.subs(t, x)).astype(float)),
             (x - 13) / (x + 37)) for x in ts]
    x, det, eig, *_ = np.array(data).T
    fig = plt.figure(figsize=(6.7, 4.65))
    gs = fig.add_gridspec(2, 2, height_ratios=[.85, 2.3], left=.105, right=.98,
                          bottom=.13, top=.91, hspace=.68, wspace=.42)
    strip = fig.add_subplot(gs[0, :])
    strip.set_xlim(12, 14); strip.set_ylim(-.5, 1.65)
    strip.broken_barh([(12.5, 1.5)], (.75, .3), facecolors='#D8E4ED')
    strip.broken_barh([(13, 1)], (0, .3), facecolors='#CDE5DC')
    strip.text(12.02, .9, 'Adjacent ratios', va='center', fontsize=8)
    strip.text(12.02, .15, 'Binary cone', va='center', fontsize=8)
    strip.text(12.54, 1.38, r'$t\geq 25/2$', ha='left', fontsize=9, color=BLUE)
    strip.text(13.04, .45, r'$t\geq13$', ha='left', fontsize=9, color=TEAL)
    strip.axvspan(12.5, 13, ymin=0, ymax=1, color='#F4DFBF', alpha=.5, zorder=-1)
    strip.plot([12.6, 12.6], [-.35, 1.1], color=RED, ls=':', lw=1)
    strip.set_yticks([]); strip.set_xticks([12, 12.5, 13, 13.5, 14])
    strip.spines[['left', 'bottom']].set_visible(False)
    strip.set_title(r'(a) Two-cell vector $b=(1,1,2,5,t)$', loc='left', pad=15)
    for k, (values, title, ylabel) in enumerate([
        (det, '(b) Exact determinant', r'$\det H=t-13$'),
        (eig, '(c) Smallest Hankel eigenvalue', r'$\lambda_{\min}(H)$'),
    ]):
        ax = fig.add_subplot(gs[1, k]); ax.axvspan(12.5, 13, color='#F4DFBF', alpha=.55)
        ax.axhline(0, color=GRAY, lw=.7); ax.axvline(13, color=TEAL, lw=.8, ls='--')
        ax.plot(x, values, color=BLUE); ax.set_xlim(12, 14)
        ax.set_xticks([12, 12.5, 13, 13.5, 14]); ax.set_xlabel(r'$t$'); ax.set_ylabel(ylabel)
        ax.set_title(title, loc='left', pad=11); ax.grid(axis='y', alpha=.17)
        y = values[np.argmin(abs(x - 12.6))]; ax.plot(12.6, y, 'o', color=RED, ms=4)
        if k == 0:
            ax.annotate(r'$t=63/5$' + '\n' + r'$\det H=-2/5$', (12.6, y), xytext=(12.07, .55),
                        fontsize=8, color=RED, arrowprops={'arrowstyle': '-', 'color': RED, 'lw': .7})
        else:
            ax.text(.03, .93, r'$(t-13)/(t+37)=-1/124$' + '\n' + r'at $t=63/5$',
                    transform=ax.transAxes, va='top', fontsize=7.7, color=RED)
    finish(fig, 'fig1_d4_hankel_vs_monotone_cone.pdf')


def figure2():
    bs = np.linspace(0, 2.3, 231)
    mp.mp.dps = 80
    hs = sorted(set(np.linspace(0, .35, 141)) | {float(mp.log(mp.mpf(11) / 10))})
    slopes = {'counterexample': (4, 3, 1, 0), 'rank_one_boundary': (3, 2, 1, 0)}
    curves = {}
    for name, a in slopes.items():
        c = [0] + [-sum(a[:n]) for n in range(1, 5)]
        vals = []
        for h in hs:
            if h == 0:
                val = mp.mpf(0)
            else:
                b = [mp.exp(mp.mpf(str(h)) * v) for v in c]
                val = mp.eigsy(mp.matrix([[b[i + j] for j in range(3)] for i in range(3)]),
                               eigvals_only=True)[0]
            vals.append(float(val))
        curves[name] = vals
    fig = plt.figure(figsize=(6.7, 5.45))
    gs = fig.add_gridspec(2, 2, left=.105, right=.98, top=.92, bottom=.04,
                          height_ratios=[1.3, 1.0], hspace=.55, wspace=.4)
    ax = fig.add_subplot(gs[0, 0]); ax.axvspan(0, 1, color='#CDE5DC', alpha=.65)
    ax.axhline(0, color=GRAY, lw=.7); ax.plot(bs, 1 - bs ** 2, color=BLUE)
    ax.plot([1, 2], [0, -3], 'o', color=RED, ms=4)
    ax.text(.08, .09, r'$\mathcal{C}_2$', transform=ax.transAxes, color=TEAL, fontsize=12)
    ax.annotate(r'$(1,2,1)$' + '\n' + r'$\det=-3$', (2, -3), xytext=(1.25, .5),
                fontsize=8, color=RED, arrowprops={'arrowstyle': '-', 'color': RED, 'lw': .7})
    ax.set(xlim=(0, 2.3), ylim=(-4.5, 1.3), xlabel=r'$\delta_2$ with $\delta_1=\delta_3=1$',
           ylabel=r'$\delta_1\delta_3-\delta_2^2$')
    ax.set_title('(a) Moment-cone slice', loc='left', pad=12)
    ax = fig.add_subplot(gs[0, 1]); ax.axhline(0, color=GRAY, lw=.7)
    ax.plot(hs, curves['rank_one_boundary'], color=TEAL, label=r'$(3,2,1,0)$')
    ax.plot(hs, curves['counterexample'], color=RED, label=r'$(4,3,1,0)$')
    h0 = float(mp.log(mp.mpf(11) / 10)); y0 = curves['counterexample'][hs.index(h0)]
    ax.plot(h0, y0, 'o', color=RED, ms=4)
    ax.annotate(r'$h=\log(11/10)$', (h0, y0), xytext=(.017, -.004), fontsize=7.8,
                arrowprops={'arrowstyle': '-', 'color': RED, 'lw': .7})
    ax.set(xlim=(0, .35), xlabel=r'Pair spacing $h=y-x$',
           ylabel=r'$\lambda_{\min}(\widetilde{H}(h))$')
    ax.set_title('(b) Smooth pair matrices', loc='left', pad=12)
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    tableax = fig.add_subplot(gs[1, :]); tableax.axis('off')
    tableax.set_title('(c) Exact constant-slope cases on the open interval (0,1)', loc='left', pad=10)
    cases = [
        ('Zero', '(0,0,0,0)', '(0,0,0)', '0', 'Yes'),
        ('First axis', '(1,0,0,0)', '(1,0,0)', '0', 'Yes'),
        ('Second axis', '(1,1,1,0)', '(0,0,1)', '0', 'Yes'),
        ('Rank one', '(3,2,1,0)', '(1,1,1)', '0', 'Yes'),
        ('Counterexample', '(4,3,1,0)', '(1,2,1)', '−3', 'No'),
    ]
    for _, s, g, d, extend in cases:
        a = tuple(map(int, s.strip('()').split(',')))
        gaps = [a[i] - a[i + 1] for i in range(3)]
        assert tuple(gaps) == tuple(map(int, g.strip('()').split(',')))
        assert (gaps[0] * gaps[2] - gaps[1] ** 2 >= 0) == (extend == 'Yes')
    tab = tableax.table(cellText=cases,
                        colLabels=['Case', 'Slopes $a$', r'Gaps $\delta$', 'Det.', 'Extendible'],
                        cellLoc='center', colWidths=[.24, .23, .23, .12, .18], bbox=[0, 0, 1, .96])
    tab.auto_set_font_size(False); tab.set_fontsize(8)
    for (r, c), cell in tab.get_celld().items():
        cell.set_edgecolor('#DCE1E4'); cell.set_linewidth(.4)
        if r == 0:
            cell.set_facecolor('#EAF0F4')
        if r == 5:
            cell.set_text_props(color=RED)
    finish(fig, 'fig2_smooth_log_derivative_cone.pdf')


def figure3(a, b, c, summary, models):
    fig = plt.figure(figsize=(6.7, 5.7))
    gs = fig.add_gridspec(2, 2, left=.09, right=.98, top=.92, bottom=.21,
                          height_ratios=[1.12, 1.35], hspace=.65, wspace=.47)
    ax = fig.add_subplot(gs[0, :]); ax.axis('off')
    ax.set_title('(a) Exact finite-partition reconstruction coverage', loc='left', pad=12)
    author_cases = [(2, 4), (3, 4), (4, 3), (4, 4), (5, 3), (6, 3)]
    rows = []
    for d in range(2, 7):
        mm = [r for r in models if r['d'] == d]
        vals = [sum(r[k] for r in mm) for k in ['occupancy_classes', 'labelled_tuples', 'zero_mass_components']]
        rows.append([str(d), f'{sum(m ** d for dd, m in author_cases if dd == d):,}',
                     *[f'{v:,}' if mm else '—' for v in vals]])
    assert sum(m ** d for d, m in author_cases) == a['grid_tuples_verified_exact']
    table = ax.table(cellText=rows,
                     colLabels=['Dimension', 'Main: tuples', 'Indep.: classes', 'Indep.: tuples', 'Indep.: zero mass'],
                     cellLoc='center', bbox=[0, 0, 1, .94], colWidths=[.14, .22, .21, .22, .21])
    table.auto_set_font_size(False); table.set_fontsize(8)
    for (r, col), cell in table.get_celld().items():
        cell.set_edgecolor('#DCE1E4'); cell.set_linewidth(.4)
        if r == 0:
            cell.set_facecolor('#EAF0F4')
    ax = fig.add_subplot(gs[1, 0]); labels = ['Main suite', 'Separate suite', 'Independent audit']
    pos = ax.get_position(); ax.set_position([.245, pos.y0, .29, pos.height])
    suite = [summary[k] for k in ['author_main', 'author_separate', 'referee']]
    y = np.arange(3)
    exact = [r['exact'] for r in suite]; numeric = [r['numeric'] for r in suite]
    ax.barh(y, exact, color=BLUE, height=.5, label='Exact')
    ax.barh(y, numeric, left=exact, color='#D9A058', height=.5, label='Numerical')
    for i, r in enumerate(suite):
        ax.text(r['total'] + 110, i, f"{r['total']:,}", va='center', fontsize=8)
    ax.set_yticks(y, labels); ax.invert_yaxis(); ax.set_xlim(0, 10300)
    ax.set_xticks([0, 4000, 8000], ['0', '4,000', '8,000']); ax.set_xlabel('Passing assertions')
    ax.set_title('(b) Replayed verification suites', loc='left', x=-.53, pad=12)
    ax.legend(frameon=False, fontsize=7.8, loc='upper right', bbox_to_anchor=(1, -.32))
    ax.grid(axis='x', alpha=.15)
    ax = fig.add_subplot(gs[1, 1]); stats = c['model_statistics']
    accepted = [stats[f'arbitrary_d{d}_accepted'] for d in [4, 5, 6]]
    rejected = [stats[f'arbitrary_d{d}_rejected'] for d in [4, 5, 6]]
    ax.bar([4, 5, 6], accepted, color=TEAL, width=.56, label='Pass pair test')
    ax.bar([4, 5, 6], rejected, bottom=accepted, color='#E8B3AC', width=.56, label='Fail pair test')
    for d, p in zip([4, 5, 6], accepted):
        ax.text(d, 36, f'{p}/35', ha='center', fontsize=8)
    ax.set(xlim=(3.5, 6.5), ylim=(0, 41), xticks=[4, 5, 6],
           xlabel=r'Dimension $d$', ylabel='Three-cell models')
    ax.set_title('(c) Monotone-ratio models', loc='left', pad=12)
    ax.legend(frameon=False, fontsize=7.4, loc='upper right', bbox_to_anchor=(1, -.32))
    finish(fig, 'fig3_verification_and_gluing_summary.pdf')


def main():
    FIG.mkdir(exist_ok=True)
    a, b, c, summary = run_suites()
    models = gluing_data()
    figure1(); figure2(); figure3(a, b, c, summary, models)
    print(json.dumps(summary, indent=2))
    print('Three clean vector PDFs generated in', FIG)


if __name__ == '__main__':
    main()
