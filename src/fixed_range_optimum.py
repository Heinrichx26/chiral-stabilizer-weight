import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / 'data' / 'energy' / 'fixed_range_optimum_design.json'
RESULTS = ROOT / 'results' / 'energy'
U_STAR = (math.pi ** 2 - 4) / (8 * math.pi)


def shells(radius):
    vectors = [(x, y) for x in range(-radius, radius + 1) for y in range(-radius, radius + 1)]
    half = [r for r in vectors if r > (0, 0)]
    return half


class Model:
    def __init__(self, radius):
        self.half = np.array(shells(radius), dtype=float)
        self.count = len(self.half)
        self.size = 1 + 3 * self.count

    def split(self, theta):
        n = self.count
        return theta[0], theta[1:1 + n], theta[1 + n:1 + 2 * n], theta[1 + 2 * n:]

    def fields(self, theta, grid):
        k = 2 * np.pi * np.arange(grid) / grid
        kx, ky = np.meshgrid(k, k, indexing='ij')
        phase = self.half[:, 0, None, None] * kx + self.half[:, 1, None, None] * ky
        cos, sin = np.cos(phase), np.sin(phase)
        c0, cy, sx, sz = self.split(theta)
        d = np.stack([np.tensordot(sx, sin, 1), c0 + np.tensordot(cy, cos, 1), np.tensordot(sz, sin, 1)])
        derivative = []
        for axis in range(2):
            weight = self.half[:, axis]
            derivative.append(np.stack([np.tensordot(sx * weight, cos, 1), -np.tensordot(cy * weight, sin, 1),
                                        np.tensordot(sz * weight, cos, 1)]))
        return d, derivative

    def bond_weight(self, theta):
        c0, cy, sx, sz = self.split(theta)
        intracell = abs(c0)
        cross = np.max(np.abs(cy) + np.abs(sx)) / 2 if self.count else 0
        internal = np.max(np.abs(sz)) / 2 if self.count else 0
        return max(intracell, cross, internal)

    def point(self, theta, k):
        c0, cy, sx, sz = self.split(theta)
        phase = self.half @ k
        cos, sin = np.cos(phase), np.sin(phase)
        d = np.array([sx @ sin, c0 + cy @ cos, sz @ sin])
        derivative = [np.array([(sx * self.half[:, a]) @ cos, -(cy * self.half[:, a]) @ sin,
                                (sz * self.half[:, a]) @ cos]) for a in range(2)]
        return d, derivative


def degree(n):
    a = n
    b = np.roll(n, -1, axis=1)
    c = np.roll(np.roll(n, -1, axis=1), -1, axis=2)
    e = np.roll(n, -1, axis=2)
    total = 0.0
    for p, q, r in ((a, b, c), (a, c, e)):
        numerator = np.einsum('i...,i...->...', p, np.cross(q, r, axis=0))
        denominator = 1 + np.einsum('i...,i...->...', p, q) + np.einsum('i...,i...->...', q, r) + \
            np.einsum('i...,i...->...', r, p)
        total += np.sum(2 * np.arctan2(numerator, denominator))
    return total / (4 * np.pi)


def evaluate(model, theta, grid):
    d, derivative = model.fields(theta, grid)
    norm = np.linalg.norm(d, axis=0)
    gap = norm.min()
    velocity = [np.linalg.norm(item, axis=0).max() for item in derivative]
    chern = degree(d / norm)
    cost = (norm.mean() - model.bond_weight(theta)) / 2
    return {'gap': float(gap), 'vx': float(velocity[0]), 'vy': float(velocity[1]), 'chern': float(chern),
            'cost': float(cost), 'coefficient': float(cost * velocity[0] * velocity[1] / (max(abs(round(chern)), 1) * gap ** 3))}


def objective(theta, model, grid):
    record = evaluate(model, theta, grid)
    if abs(round(record['chern'])) < 1 or record['gap'] < 1e-3 or record['cost'] < 0:
        return 50.0
    return math.log(record['coefficient'])


def qwz(model):
    theta = np.zeros(model.size)
    theta[0] = -1.0
    c0, cy, sx, sz = model.split(theta)
    for index, (x, y) in enumerate(model.half):
        if (x, y) in ((1, 0), (0, 1)):
            theta[1 + index] = 1.0
        if (x, y) == (1, 0):
            theta[1 + model.count + index] = 1.0
        if (x, y) == (0, 1):
            theta[1 + 2 * model.count + index] = 1.0
    return theta


def search(task):
    radius, start, grid, iterations, seed = task[:5]
    model = Model(radius)
    rng = np.random.default_rng(seed)
    if len(task) > 5:
        base, scale = embed(model, *task[5]), task[6]
        theta = base if start == 0 else base + rng.normal(0, scale, model.size)
    else:
        theta = qwz(model) if start == 0 else qwz(model) + rng.normal(0, .35, model.size)
    best = minimize(objective, theta, args=(model, grid), method='Nelder-Mead',
                    options={'maxiter': iterations, 'maxfev': iterations, 'xatol': 1e-7, 'fatol': 1e-9})
    best = minimize(objective, best.x, args=(model, grid), method='Powell',
                    options={'maxiter': iterations, 'maxfev': 6 * iterations, 'xtol': 1e-6, 'ftol': 1e-9})
    return radius, start, best.x.tolist(), float(best.fun)


def embed(model, radius, parameters):
    source = Model(radius)
    c0, cy, sx, sz = source.split(np.asarray(parameters))
    theta = np.zeros(model.size)
    theta[0] = c0
    lookup = {tuple(map(int, r)): i for i, r in enumerate(model.half)}
    for i, r in enumerate(source.half):
        j = lookup[tuple(map(int, r))]
        theta[1 + j], theta[1 + model.count + j], theta[1 + 2 * model.count + j] = cy[i], sx[i], sz[i]
    return theta


def refine(model, theta, grid):
    theta = np.array(theta)
    record = evaluate(model, theta, grid)
    d, derivative = model.fields(theta, grid)
    step = 2 * np.pi / grid

    def extremum(values, function, sign):
        flat = np.argsort(sign * values.ravel())[:12]
        best = None
        for index in flat:
            start = np.array(np.unravel_index(index, values.shape), dtype=float) * step
            found = minimize(lambda k: sign * function(k), start, method='Nelder-Mead',
                             options={'xatol': 1e-12, 'fatol': 1e-15, 'maxiter': 4000})
            value = sign * found.fun
            best = value if best is None else (min(best, value) if sign > 0 else max(best, value))
        return best

    gap = extremum(np.linalg.norm(d, axis=0), lambda k: np.linalg.norm(model.point(theta, k)[0]), 1)
    velocity = [extremum(np.linalg.norm(derivative[a], axis=0),
                         lambda k, a=a: np.linalg.norm(model.point(theta, k)[1][a]), -1) for a in range(2)]
    record['gap'], record['vx'], record['vy'] = float(min(gap, record['gap'])), float(max(velocity[0], record['vx'])), \
        float(max(velocity[1], record['vy']))
    chern = max(abs(round(record['chern'])), 1)
    record['coefficient'] = record['cost'] * record['vx'] * record['vy'] / (chern * record['gap'] ** 3)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['smoke', 'full', 'seeded_smoke', 'seeded', 'refined',
                                        'range3_smoke', 'range3_full'])
    mode = parser.parse_args().mode
    design = json.loads(DESIGN.read_text(encoding='utf8'))[mode]
    extra = ()
    if 'source' in design:
        source = json.loads((RESULTS / design['source']).read_text(encoding='utf8'))
        pool = []
        for entry in source['ranges']:
            pool += [(entry['range'], item['parameters'], item['coefficient']) for item in entry['best']]
        pool.sort(key=lambda item: item[2])
        seeds = pool[:design['seeds']]
    tasks = []
    for radius in design['ranges']:
        for start in range(design['restarts']):
            task = (radius, start, design['grid'], design['iterations'], design['seed'] + 1000 * radius + start)
            if 'source' in design:
                usable = [s for s in seeds if s[0] <= radius]
                choice = usable[start % len(usable)]
                task = task + ((choice[0], choice[1]), design['perturbation'] * (start > 0))
            tasks.append(task)
    workers = max(1, min(len(tasks), (os.cpu_count() or 2) - 2))
    with ProcessPoolExecutor(workers) as pool:
        found = list(pool.map(search, tasks))
    result = {'mode': mode, 'u_star': U_STAR, 'ranges': []}
    for radius in design['ranges']:
        model = Model(radius)
        rows = sorted((item for item in found if item[0] == radius), key=lambda item: item[3])
        baseline = refine(model, qwz(model), design['final_grid'])
        best = []
        for _, start, theta, value in rows[:3]:
            record = refine(model, theta, design['final_grid'])
            record.update({'start': start, 'search_value': math.exp(value), 'parameters': theta})
            best.append(record)
        result['ranges'].append({'range': radius, 'qwz': baseline, 'best': best,
                                 'all_search_values': [math.exp(item[3]) for item in rows]})
        print(radius, 'qwz', round(baseline['coefficient'], 5), 'best', [round(item['coefficient'], 5) for item in best],
              [round(item['chern'], 3) for item in best], [round(item['gap'], 4) for item in best])
    target = RESULTS / f'fixed_range_optimum_{mode}.json'
    target.write_text(json.dumps(result, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()

