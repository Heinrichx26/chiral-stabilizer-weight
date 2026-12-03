import argparse
import bisect
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits


OUTPUT = Path(__file__).resolve().parents[1] / 'results' / 'energy'
UNIT = 10**7


def mode_envelope(record):
    scale = record['spectral_scale']
    mesh = record['mesh']
    increment = math.ceil(Fraction(710 * scale, 113 * mesh))
    total_points = (mesh // 2)**2
    weights = [Fraction(0)]
    capacities = [Fraction(0)]
    slopes = []
    for level, frequency in record['spectral_bins']:
        slope = min(Fraction(3), Fraction(level + increment, scale))
        count = Fraction(2 * frequency, total_points)
        slopes.append(slope)
        weights.append(weights[-1] + count)
        capacities.append(capacities[-1] + count * slope)
    assert weights[-1] == 2 and all(a >= b for a, b in zip(slopes, slopes[1:]))

    def inverse(deficit):
        target = max(0, 2 * deficit)
        index = max(0, bisect.bisect_left(capacities, target) - 1)
        assert target <= capacities[-1]
        return weights[index] + (target - capacities[index]) / slopes[index]

    return inverse


def temperature_samples(record):
    rows = record['rows']
    assert [row['beta_tenths'] for row in rows] == list(range(51))
    return ([Fraction(row['energy_interval_nano'][1], 10**9) for row in rows],
            [[Fraction(endpoint) for endpoint in row['magnetization_interval']] for row in rows])


def interval_inputs(first, last, energy, moments):
    left = min(49, int(10 * first))
    assert Fraction(left, 10) <= first <= last <= Fraction(left + 1, 10)
    right = left + 1
    lower_values, upper_values = [], []
    for point in (first, last):
        fraction = 10 * point - left
        error = Fraction(9, 400) * fraction * (1 - fraction)
        lower_values.append((1 - fraction) * moments[left][0] + fraction * moments[right][0])
        upper_values.append((1 - fraction) * moments[left][1] + fraction * moments[right][1])
    error = Fraction(9, 1600) if last > first else error
    low = max(-1, min(lower_values) - error)
    high = min(1, max(upper_values) + error)
    assert low <= high
    square_min = 0 if low <= 0 <= high else min(low**2, high**2)
    square_max = max(low**2, high**2)
    energy_upper = energy[left] + (10 * first - left) * (energy[right] - energy[left])
    integral = (first - Fraction(left, 10)) * (energy_upper + energy[left]) / 2
    lines = []
    for index in range(left, -1, -1):
        if index < left:
            integral += (energy[index] + energy[index + 1]) / 20
        width = first - Fraction(index, 10)
        if width > 0:
            lines.append((integral / width, first / width))
    return square_min, square_max, energy_upper, lines


def certified_margin(inputs, lower_u, upper_u):
    square_min, square_max, energy_upper, lines = inputs
    if lower_u == upper_u == 0:
        return max(0, -1 - energy_upper)
    positive = max(0, upper_u) * (1 - square_min) / 4
    negative = max(0, -lower_u) * (1 + square_max) / 4
    correction = max(positive, negative)
    return max(0, -1 - min(energy + scale * correction for energy, scale in lines))


def fock_check(beta, coupling):
    side = 2
    cells = side**2
    orbitals = 2 * cells
    one_body = np.kron(np.eye(cells), np.diag([-1, 1])).astype(complex)
    pauli = (np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]))
    for site in range(cells):
        coord = divmod(site, side)
        for axis, matrix in enumerate(pauli):
            neighbor = list(coord)
            neighbor[axis] = (neighbor[axis] + 1) % side
            dst = side * neighbor[0] + neighbor[1]
            start, end = slice(2 * site, 2 * site + 2), slice(2 * dst, 2 * dst + 2)
            phase = -1 if coord[axis] == side - 1 else 1
            hop = phase * (np.diag([1, -1]) - 1j * matrix) / 2
            one_body[start, end] += hop
            one_body[end, start] += hop.conj().T
    configurations = np.arange(2**orbitals)
    occupations = (configurations[:, None] >> np.arange(orbitals)) & 1
    interaction = np.sum((occupations[:, ::2] - .5) * (occupations[:, 1::2] - .5), axis=1)
    bare = np.zeros((len(configurations), len(configurations)), complex)
    for dst, src in zip(*one_body.nonzero()):
        for column in configurations[occupations[:, src] == 1]:
            cleared = int(column) ^ (1 << int(src))
            if cleared & (1 << int(dst)):
                continue
            sign = (-1)**((int(column) & ((1 << int(src))-1)).bit_count() +
                          (cleared & ((1 << int(dst))-1)).bit_count())
            bare[cleared | (1 << int(dst)), column] += sign * one_body[dst, src]
    assert np.allclose(bare, bare.conj().T)
    eigen, frame = np.linalg.eigh(bare)
    probabilities = np.exp(-beta * eigen - logsumexp(-beta * eigen))
    free_diagonal = abs(frame)**2 @ probabilities
    mean_interaction = np.dot(free_diagonal, interaction) / cells
    moment = -np.tanh(beta * np.sqrt(3) / 2) / np.sqrt(3)
    assert abs(mean_interaction + moment**2 / 4) < 3e-13
    levels, basis = np.linalg.eigh(bare + np.diag(coupling * interaction))
    weights = np.exp(-beta * levels - logsumexp(-beta * levels))
    observed = float(weights @ np.diag(basis.conj().T @ bare @ basis).real / cells)
    filling = float((abs(basis)**2 @ weights) @ occupations.sum(axis=1) / cells)
    assert abs(filling - 1) < 1e-12
    fraction = .64
    secant = (logsumexp(-(1-fraction) * beta * eigen) - logsumexp(-beta * eigen)) / (fraction * beta * cells)
    upper = secant + (abs(coupling) - coupling * moment**2) / (4 * fraction)
    assert observed <= upper + 3e-13
    return dict(beta=beta, coupling=coupling, filling=filling, measured=observed, upper=upper)


def main(mode):
    if mode == 'full':
        assert json.loads((OUTPUT / 'centered_hubbard_smoke.json').read_text())['passed']
    record = json.loads((OUTPUT / f'thermal_cert_{mode}.json').read_text())
    assert record['passed'] and record['mode'] == mode
    energies, moments = temperature_samples(record)
    inverse = mode_envelope(record)
    beta_step = 1 if mode == 'smoke' else 5
    coupling_step = 2 if mode == 'smoke' else 20
    beta_edges = [Fraction(index, 10*beta_step) for index in range(7*beta_step, 50*beta_step + 1)]
    couplings = [Fraction(index, coupling_step) for index in range(-2*coupling_step, 3*coupling_step + 1)]
    density = []
    for first, last in zip(beta_edges, beta_edges[1:]):
        inputs = interval_inputs(first, last, energies, moments)
        density.append([math.floor(inverse(certified_margin(inputs, left, right)) * UNIT)
                        for left, right in zip(couplings, couplings[1:])])
    cases = []
    for beta in (Fraction(1), Fraction(5)):
        inputs = interval_inputs(beta, beta, energies, moments)
        for left, right in ((0, 0), (-1, 1), (0, 2), (-2, -2)):
            deficit = certified_margin(inputs, Fraction(left), Fraction(right))
            cases.append(dict(beta=int(beta), interval_u=[left, right], margin_floor=math.floor(deficit * UNIT),
                              bandwidth_floor=math.floor(2 * deficit * UNIT / 3),
                              spectrum_floor=math.floor(inverse(deficit) * UNIT)))
    with threadpool_limits(limits=1):
        tests = [fock_check(beta, coupling) for beta in ((1.,) if mode == 'smoke' else (1., 2., 5.))
                 for coupling in (-1., 1.)]
    assert cases[0]['spectrum_floor'] > 0 and cases[5]['spectrum_floor'] > 0
    assert all(case['spectrum_floor'] >= case['bandwidth_floor'] for case in cases)
    examples = [Fraction(index, 500) for index in range(311)]
    result = dict(mode=mode, passed=True, scale=UNIT, beta_edges=list(map(float, beta_edges)),
                  u_edges=list(map(float, couplings)), gate_density_floor=density, cases=cases, fock=tests,
                  deficits=list(map(float, examples)), spectral_counts=[math.floor(inverse(entry) * UNIT) for entry in examples])
    target = OUTPUT / f'centered_hubbard_{mode}.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2), encoding='utf-8')
    temporary.replace(target)
    print(mode, 'certified cells', len(density)*(len(couplings)-1), 'N_T/V floors',
          [(case['beta'], case['interval_u'], case['spectrum_floor']/UNIT) for case in cases])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Enclose the preparation cost of centered Hubbard Gibbs states.')
    parser.add_argument('mode', choices=('smoke', 'full'))
    main(parser.parse_args().mode)
