import argparse
import json
import math
from pathlib import Path

import numpy as np

from fixed_range_optimum import Model, degree
from matching_energy import optimal_matching

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results' / 'energy'
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def torus_kernel(model, theta, side):
    c0, cy, sx, sz = model.split(np.asarray(theta))
    blocks = {(0, 0): c0 * PAULI[1]}
    for (x, y), a, b, c in zip(model.half.astype(int), cy, sx, sz):
        plus = a / 2 * PAULI[1] + b / (2j) * PAULI[0] + c / (2j) * PAULI[2]
        minus = a / 2 * PAULI[1] - b / (2j) * PAULI[0] - c / (2j) * PAULI[2]
        blocks[(x, y)] = blocks.get((x, y), 0) + plus
        blocks[(-x, -y)] = blocks.get((-x, -y), 0) + minus
    cells = side * side
    a_matrix = np.zeros((2 * cells, 2 * cells), complex)
    for (x, y), block in blocks.items():
        for u in range(side):
            for v in range(side):
                source = u * side + v
                target = ((u + x) % side) * side + (v + y) % side
                a_matrix[2 * target:2 * target + 2, 2 * source:2 * source + 2] += block
    assert np.allclose(a_matrix, a_matrix.conj().T, atol=1e-10)
    h = -1j * a_matrix
    assert np.max(np.abs(h.imag)) < 1e-10
    h = h.real
    assert np.allclose(h, -h.T, atol=1e-10)
    return h, a_matrix


def certified(model, theta, grid):
    c0, cy, sx, sz = model.split(np.asarray(theta))
    r = model.half
    coef = np.abs(np.stack([sx, cy, sz]))
    first = [float(np.linalg.norm(coef @ np.abs(r[:, j]))) for j in range(2)]
    second = [[float(np.linalg.norm(coef @ np.abs(r[:, i] * r[:, j]))) for j in range(2)] for i in range(2)]
    jac = math.hypot(*first)
    hess = [math.hypot(*second[j]) for j in range(2)]
    best = None
    for offset in (0.0, .5):
        k = 2 * np.pi * (np.arange(grid) + offset) / grid
        kx, ky = np.meshgrid(k, k, indexing='ij')
        phase = r[:, 0, None, None] * kx + r[:, 1, None, None] * ky
        cos, sin = np.cos(phase), np.sin(phase)
        d = np.stack([np.tensordot(sx, sin, 1), c0 + np.tensordot(cy, cos, 1), np.tensordot(sz, sin, 1)])
        der = [np.stack([np.tensordot(sx * r[:, a], cos, 1), -np.tensordot(cy * r[:, a], sin, 1),
                         np.tensordot(sz * r[:, a], cos, 1)]) for a in range(2)]
        norm = np.linalg.norm(d, axis=0)
        vel = [float(np.linalg.norm(item, axis=0).max()) for item in der]
        record = (float(norm.min()), vel, float(norm.mean()))
        best = record if best is None else (min(best[0], record[0]), [max(a, b) for a, b in zip(best[1], record[1])],
                                            best[2])
    delta = 2 * np.pi / grid / math.sqrt(2)
    gap = best[0] - jac * delta
    vel = [best[1][j] + hess[j] * delta for j in range(2)]
    curvature = sum(math.hypot(*second[j]) for j in range(2)) + jac ** 2 / gap
    mean_upper = best[2] + (2 * np.pi / grid) ** 2 * curvature / 24
    cost = (mean_upper - model.bond_weight(theta)) / 2
    return {'grid': grid, 'gap_lower': gap, 'velocity_upper': vel, 'cost_upper': cost,
            'coefficient_upper': cost * vel[0] * vel[1] / gap ** 3}


def verify(radius, theta, side, grid):
    model = Model(radius)
    theta = np.asarray(theta)
    h, a_matrix = torus_kernel(model, theta, side)
    finite_ground = -np.sum(np.abs(np.linalg.eigvalsh(a_matrix))) / 4 / side ** 2
    finite_stab = optimal_matching(h) / side ** 2
    d, derivative = model.fields(theta, grid)
    norm = np.linalg.norm(d, axis=0)
    shifted = model.fields(theta, grid)
    k = 2 * np.pi * (np.arange(grid) + .5) / grid
    bulk = []
    for offset in (0.0, .5):
        grid_k = 2 * np.pi * (np.arange(grid) + offset) / grid
        kx, ky = np.meshgrid(grid_k, grid_k, indexing='ij')
        phase = model.half[:, 0, None, None] * kx + model.half[:, 1, None, None] * ky
        c0, cy, sx, sz = model.split(theta)
        vec = np.stack([np.tensordot(sx, np.sin(phase), 1), c0 + np.tensordot(cy, np.cos(phase), 1),
                        np.tensordot(sz, np.sin(phase), 1)])
        bulk.append(-float(np.mean(np.linalg.norm(vec, axis=0))) / 2)
    return {'range': radius, 'side': side, 'finite_ground': float(finite_ground), 'finite_stab': float(finite_stab),
            'finite_cost': float(finite_stab - finite_ground), 'bulk_ground': bulk,
            'bulk_cost': float(finite_stab - bulk[1]), 'formula_stab': -model.bond_weight(theta) / 2,
            'grid_gap': float(norm.min()),
            'grid_velocity': [float(np.linalg.norm(item, axis=0).max()) for item in derivative],
            'chern': float(degree(d / norm))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['smoke', 'full'])
    parser.add_argument('--source', default='full')
    args = parser.parse_args()
    data = json.loads((RESULTS / f'fixed_range_optimum_{args.source}.json').read_text(encoding='utf8'))
    sides, grid = ((6,), 512) if args.mode == 'smoke' else ((8, 10, 12), 2048)
    rows = []
    for entry in data['ranges']:
        best = entry['best'][0]
        for side in sides:
            if side <= 2 * entry['range']:
                continue
            row = verify(entry['range'], best['parameters'], side, grid)
            row['optimized'] = {key: best[key] for key in ('gap', 'vx', 'vy', 'cost', 'coefficient')}
            row['coefficient_check'] = row['bulk_cost'] * max(row['grid_velocity'][0], best['vx']) * \
                max(row['grid_velocity'][1], best['vy']) / min(row['grid_gap'], best['gap']) ** 3
            rows.append(row)
            print(entry['range'], side, round(row['finite_cost'], 6), round(row['bulk_cost'], 6),
                  round(best['cost'], 6), round(row['formula_stab'], 6), round(row['finite_stab'], 6),
                  round(row['chern'], 4), round(row['coefficient_check'], 5))
        cert = certified(Model(entry['range']), best['parameters'], 4096 if args.mode == 'full' else 512)
        rows.append({'range': entry['range'], 'certified': cert})
        print(entry['range'], 'certified', round(cert['coefficient_upper'], 5))
        if args.mode == 'smoke':
            break
    (RESULTS / f'fixed_range_verify_{args.source}_{args.mode}.json').write_text(json.dumps(rows, indent=2),
                                                                             encoding='utf8')


if __name__ == '__main__':
    main()
