import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from matching_energy import optimal_matching

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / 'data' / 'energy' / 'local_bound_design.json'
RESULTS = ROOT / 'results' / 'energy'
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def vector(name, k, params):
    m, a = params
    kx, ky = k[0], k[1]
    if name == 'honeycomb':
        d = np.array([1 + np.cos(kx) + np.cos(ky), np.sin(kx) + np.sin(ky),
                      (np.sin(kx) - np.sin(ky) + np.sin(ky - kx)) / 3])
    else:
        d = np.array([np.sin(kx), np.sin(ky), np.cos(kx) + np.cos(ky) - m])
    return d * (1 + a * (1 + np.cos(kx)) * (1 + np.cos(ky)) / 4)


def slopes(name, k, a, step=1e-6):
    d = vector(name, k, a)
    energy = np.linalg.norm(d, axis=0)
    out = []
    for axis in range(2):
        shift = np.zeros_like(k)
        shift[axis] = step
        plus, minus = vector(name, k + shift, a), vector(name, k - shift, a)
        derivative = (plus / np.linalg.norm(plus, axis=0) - minus / np.linalg.norm(minus, axis=0)) / (2 * step)
        out.append(np.linalg.norm(derivative, axis=0) / 2)
    return energy, out


def ratio(name, k, a):
    energy, (gx, gy) = slopes(name, np.asarray(k, float), a)
    return gx * gy / energy


def refine_max(function, values, grid):
    flat = np.argsort(-values.ravel())[:10]
    best = -np.inf
    for index in flat:
        start = 2 * np.pi * np.array(np.unravel_index(index, values.shape)) / grid
        found = minimize(lambda k: -function(k), start, method='Nelder-Mead',
                         options={'xatol': 1e-11, 'fatol': 1e-14, 'maxiter': 3000})
        best = max(best, -found.fun, values.ravel()[index])
    return float(best)


def refine_min(function, values, grid):
    return -refine_max(lambda k: -function(k), -values, grid)


def kernel(name, a, side, grid=64):
    k = 2 * np.pi * np.arange(grid) / grid
    kk = np.array(np.meshgrid(k, k, indexing='ij'))
    d = vector(name, kk, a)
    bloch = np.einsum('iab,ixy->xyab', PAULI, d)
    hop = np.fft.ifft2(bloch, axes=(0, 1))
    cells = side * side
    t = np.zeros((2 * cells, 2 * cells), complex)
    for x in range(side):
        for y in range(side):
            for rx in range(-3, 4):
                for ry in range(-3, 4):
                    amp = hop[rx % grid, ry % grid]
                    if np.max(np.abs(amp)) < 1e-12:
                        continue
                    source = x * side + y
                    target = ((x + rx) % side) * side + (y + ry) % side
                    t[2 * source:2 * source + 2, 2 * target:2 * target + 2] += amp
    t = (t + t.conj().T) / 2
    real, imag = t.real, t.imag
    h = np.block([[imag, real], [-real, imag]])
    assert np.allclose(h, -h.T, atol=1e-10)
    return h, t


def intracell(h, side):
    cells = side * side
    n = 2 * cells
    sub = np.zeros_like(h)
    for c in range(cells):
        idx = [2 * c, 2 * c + 1, n + 2 * c, n + 2 * c + 1]
        sub[np.ix_(idx, idx)] = h[np.ix_(idx, idx)]
    return optimal_matching(sub)


def evaluate(name, a, design):
    grid = design['grid']
    k = 2 * np.pi * np.arange(grid) / grid
    kk = np.array(np.meshgrid(k, k, indexing='ij'))
    energy, (gx, gy) = slopes(name, kk, a)
    gap = refine_min(lambda q: np.linalg.norm(vector(name, np.asarray(q, float), a)), energy, grid)
    gmax = [refine_max(lambda q, i=i: slopes(name, np.asarray(q, float), a)[1][i], s, grid)
            for i, s in enumerate((gx, gy))]
    local = refine_max(lambda q: ratio(name, q, a), gx * gy / energy, grid)
    fine = design['energy_grid']
    q = 2 * np.pi * (np.arange(fine) + .5) / fine
    qq = np.array(np.meshgrid(q, q, indexing='ij'))
    e0 = -float(np.mean(np.linalg.norm(vector(name, qq, a), axis=0)))
    side = design['side']
    h, t = kernel(name, a, side)
    spectrum = np.linalg.eigvalsh(t)
    stab = optimal_matching(h) / side ** 2
    stab_intra = intracell(h, side) / side ** 2
    cost = stab - e0
    chern = 2
    return {'model': name, 'modulation': a, 'gap': gap, 'G': gmax, 'cost': cost, 'stab': stab,
            'finite_ground': float(-np.sum(np.abs(spectrum)) / 2 / side ** 2), 'bulk_ground': e0,
            'intracell_stab': stab_intra, 'intracell_optimal': bool(abs(stab - stab_intra) < 1e-9),
            'global_lambda': gmax[0] * gmax[1] / gap, 'local_lambda': local,
            'global_bound': chern / (8 * math.pi * gmax[0] * gmax[1] / gap),
            'local_bound': chern / (8 * math.pi * local)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['smoke', 'full'])
    mode = parser.parse_args().mode
    design = json.loads(DESIGN.read_text(encoding='utf8'))[mode]
    rows = []
    for name, m, a in design['cases']:
        row = evaluate(name, (m, a), design)
        rows.append(row)
        print(name, a, {key: (round(v, 5) if isinstance(v, float) else v) for key, v in row.items()
                        if key in ('gap', 'cost', 'stab', 'finite_ground', 'bulk_ground', 'intracell_optimal',
                                   'global_bound', 'local_bound')})
    (RESULTS / f'local_bound_{mode}.json').write_text(json.dumps({'mode': mode, 'rows': rows}, indent=2),
                                                      encoding='utf8')


if __name__ == '__main__':
    main()


