import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

from hubbard_cluster import hopping, sector_basis
from matching_energy import optimal_matching

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / 'data' / 'energy' / 'natural_orbital_design.json'
RESULTS = ROOT / 'results' / 'energy'


def majorana(one_body):
    real, imag = one_body.real, one_body.imag
    return np.block([[imag, real], [-real, imag]])


def covariance(density):
    eye = np.eye(len(density))
    re, im = density.real, density.imag
    return np.block([[-2 * im, 2 * re - eye], [-(2 * re - eye), -2 * im]])


def ground(shape, twists, coupling):
    one = hopping(shape, twists)
    modes = len(one)
    cells = modes // 2
    states, onsite, (rows, cols, targets, sources, phases) = sector_basis(modes, cells)
    size = len(states)
    values = phases * one[targets, sources]
    matrix = coo_matrix((values, (rows, cols)), shape=(size, size)).tocsr()
    matrix = matrix + coo_matrix((coupling * onsite, (np.arange(size), np.arange(size))), shape=(size, size)).tocsr()
    levels, vectors = eigsh(matrix, k=2, which='SA', tol=1e-12)
    order = np.argsort(levels)
    levels, psi = levels[order], vectors[:, order[0]]
    density = np.zeros((modes, modes), complex)
    weights = psi.conj()[rows] * psi[cols] * phases
    np.add.at(density, (targets, sources), weights)
    density = (density + density.conj().T) / 2
    return one, density, levels, cells


def normal_energies(one):
    return np.sort(np.abs(np.linalg.eigvalsh(one)))[::-1]


def inverse_sum(energies, target):
    if target <= 0:
        return 0.0
    total = 0.0
    for count, value in enumerate(energies):
        if total + value >= target:
            return count + (target - total) / value
        total += value
    return float(len(energies))


def certify(task):
    shape, twists, coupling = task
    one, density, levels, cells = ground(tuple(shape), np.array(twists), coupling)
    gamma = covariance(density)
    b = 1j * gamma
    eig, frame = np.linalg.eigh(b)
    sign_b = (frame * np.sign(eig)) @ frame.conj().T
    kernel_f = (1j * sign_b).real
    assert np.allclose(kernel_f, -kernel_f.T, atol=1e-9)
    weight = -2 * optimal_matching(kernel_f)
    natural = 0.5 * np.sum(np.abs(eig)) - weight
    kernel = majorana(one)
    stab = optimal_matching(kernel)
    energy = float(np.real(np.sum(one * density)))
    check = float(np.real(np.trace(1j * kernel @ b))) / 4 + float(np.real(np.trace(one))) / 2
    assert abs(check - energy) < 1e-8, (check, energy)
    deficit = 2 * (stab - energy)
    physical = inverse_sum(normal_energies(one), deficit)
    occupations = np.linalg.eigvalsh(density)
    purity = float(np.sum(1 - np.abs(1 - 2 * occupations)) / 2 / cells)
    return {'shape': list(shape), 'twists': list(twists), 'coupling': coupling, 'cells': cells,
            'many_body_gap': float(levels[1] - levels[0]), 'kinetic_energy': energy / cells,
            'stabilizer_threshold': stab / cells, 'natural_orbital_gates': natural / cells,
            'energy_gates': physical / cells, 'purity_deficit': purity, 'occupations': occupations.tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['smoke', 'full'])
    mode = parser.parse_args().mode
    design = json.loads(DESIGN.read_text(encoding='utf8'))[mode]
    tasks = [(shape, [t * math.pi for t in design['twist']], u) for shape in design['shapes']
             for u in design['couplings']]
    workers = max(1, min(len(tasks), design.get('workers', 4)))
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(certify, tasks))
    for row in rows:
        print(row['shape'], row['coupling'], round(row['many_body_gap'], 4), round(row['kinetic_energy'], 5),
              round(row['purity_deficit'], 5), 'NO', round(row['natural_orbital_gates'], 5),
              'H', round(row['energy_gates'], 5))
    (RESULTS / f'natural_orbital_{mode}.json').write_text(json.dumps({'mode': mode, 'rows': rows}, indent=2),
                                                          encoding='utf8')


if __name__ == '__main__':
    main()

