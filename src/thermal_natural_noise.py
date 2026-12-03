import argparse
import json
import math
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.linalg import eigh
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from hubbard_cluster import hopping, sector_basis, sector_matrix
from matching_energy import optimal_matching
from natural_orbital import covariance

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / 'data' / 'energy' / 'thermal_natural_noise_design.json'
OUTPUT = ROOT / 'results' / 'energy'


def thermal_levels(shape, twists, coupling):
    hopping_matrix = hopping(shape, twists)
    modes = len(hopping_matrix)
    kinetic, onsite = sector_matrix(hopping_matrix, modes // 2)
    levels, states = eigh(kinetic + np.diag(coupling * onsite), driver='evd')
    return levels, states, modes


def thermal_density(spectrum, beta):
    levels, states, modes = spectrum
    probabilities = np.exp(-beta * levels - logsumexp(-beta * levels))
    gibbs = (states * probabilities) @ states.conj().T
    _, _, (rows, columns, targets, sources, phases) = sector_basis(modes, modes // 2)
    density = np.zeros((modes, modes), dtype=complex)
    np.add.at(density, (targets, sources), gibbs[columns, rows] * phases)
    assert np.max(np.abs(density - density.conj().T)) < 1e-11
    occupations = np.linalg.eigvalsh(density)
    assert occupations.min() >= -1e-11 and occupations.max() <= 1 + 1e-11
    assert abs(np.trace(density).real - modes / 2) < 1e-10
    return density


def sign_kernel(skew):
    spectrum, frame = eigh(1j * skew)
    signs = np.where(np.abs(spectrum) < 1e-12, 0, np.sign(spectrum))
    kernel = ((frame * signs) @ frame.conj().T).imag
    return (kernel - kernel.T) / 2, spectrum


def frozen_witness(skew):
    kernel, _ = sign_kernel(skew)
    scale = 2 ** 20
    integer = np.rint(scale * kernel).astype(np.int64)
    gram_row_sum = int(np.max(np.abs(integer.T @ integer).sum(axis=1)))
    denominator = max(scale, 1 + math.isqrt(max(0, gram_row_sum - 1)))
    graph = nx.Graph()
    graph.add_weighted_edges_from((int(row), int(col), abs(int(integer[row, col])))
                                  for row, col in zip(*np.nonzero(np.triu(integer, 1))))
    pairs = nx.max_weight_matching(graph)
    weight = sum(abs(int(integer[row, col])) for row, col in pairs) / denominator
    return integer / denominator, weight


def trial(gamma, shots, flip, uncertainty, failure, rng, true_flip):
    indices = np.triu_indices(len(gamma), 1)
    modes = len(gamma) // 2
    weights = 1 + np.abs(indices[0] % modes - indices[1] % modes)
    visibility = (1 - 2 * flip) ** weights
    deviations = np.maximum((1 - 2 * (flip - uncertainty)) ** weights / visibility - 1,
                            1 - (1 - 2 * (flip + uncertainty)) ** weights / visibility)
    actual = (1 - 2 * true_flip) ** weights
    probabilities = np.clip((1 + actual * gamma[indices]) / 2, 0, 1)
    pilot_counts = rng.binomial(shots, probabilities)
    pilot = np.zeros_like(gamma)
    pilot[indices] = (2 * pilot_counts / shots - 1) / visibility
    witness, matching = frozen_witness(pilot - pilot.T)
    coefficients = witness[indices]
    heldout_counts = rng.binomial(shots, probabilities)
    value = float((coefficients / visibility) @ (2 * heldout_counts / shots - 1) - matching)
    radius = math.sqrt(2 * math.log(1 / failure) * np.sum((coefficients / visibility) ** 2) / shots)
    calibration = min(np.abs(coefficients) @ deviations,
                      math.sqrt(modes) * np.linalg.norm(coefficients * deviations))
    frozen_exact = float(coefficients @ gamma[indices] - matching)
    assert np.linalg.norm(witness, 2) < 1 + 1e-13
    assert abs(coefficients @ ((actual / visibility - 1) * gamma[indices])) <= calibration + 1e-12
    return {'raw_estimate': value, 'statistical_allowance': radius, 'calibration_allowance': float(calibration),
            'lower': max(0., value - radius - calibration - 1e-10), 'frozen_exact': frozen_exact,
            'covered': bool(value - radius - calibration <= frozen_exact + 1e-10),
            'pilot_plus': pilot_counts.tolist(), 'validation_plus': heldout_counts.tolist()}


def twist_chern(shape, coupling, betas, mesh):
    cells = math.prod(shape)
    frames = {beta: np.empty((mesh, mesh, 2*cells, cells), complex) for beta in betas}
    gaps = dict.fromkeys(betas, 1.)
    for horizontal, vertical in np.ndindex(mesh, mesh):
        spectrum = thermal_levels(shape, 2*np.pi*np.array([horizontal, vertical])/mesh, coupling)
        for beta in betas:
            occupations, orbitals = eigh(thermal_density(spectrum, beta).T)
            gaps[beta] = min(gaps[beta], float(occupations[cells] - occupations[cells-1]))
            frames[beta][horizontal, vertical] = orbitals[:, -cells:]
    result = []
    for beta, grid in frames.items():
        adjoint = grid.conj().swapaxes(-1, -2)
        horizontal = np.linalg.det(adjoint @ np.roll(grid, -1, axis=0))
        vertical = np.linalg.det(adjoint @ np.roll(grid, -1, axis=1))
        minimum = min(np.abs(horizontal).min(), np.abs(vertical).min())
        assert minimum > 1e-6
        phase = np.angle(horizontal * np.roll(vertical, -1, 0) * np.roll(horizontal.conj(), -1, 1) * vertical.conj())
        result.append({'shape': shape, 'coupling': coupling, 'beta': beta, 'mesh': mesh,
                       'electron_chern': float(phase.sum()/(2*np.pi)), 'occupation_gap': gaps[beta],
                       'minimum_link_modulus': float(minimum), 'maximum_plaquette_phase': float(np.abs(phase).max())})
    return result


def run(mode):
    design = json.loads(DESIGN.read_text(encoding='utf8'))[mode]
    shape = tuple(design['shape'])
    cells = math.prod(shape)
    flip, uncertainty = design['readout_bit_flip_probability'], design['readout_calibration_error']
    failure = (1 - design['confidence']) / (2 * len(design['beta']) * len(design['couplings'])
                                            * len(design['shots_per_bilinear']))
    rows, twists = [], []
    for coupling in design['couplings']:
        spectrum = thermal_levels(shape, np.pi * np.array(design['twist']), coupling)
        for index, beta in enumerate(design['beta']):
            density = thermal_density(spectrum, beta)
            gamma = covariance(density)
            kernel, eigenvalues = sign_kernel(gamma)
            exact = float(.5 * np.sum(np.abs(eigenvalues)) + 2 * optimal_matching(kernel))
            assert abs(exact - (.5*np.sum(gamma*kernel) + 2*optimal_matching(kernel))) < 1e-10
            pairs = len(gamma)*(len(gamma)-1)//2
            records = []
            for shots in design['shots_per_bilinear']:
                trials = []
                for repeat in range(design['replicates']):
                    rng = np.random.default_rng([design['seed'], int(coupling*100), index, shots, repeat])
                    true_flip = flip if repeat == 0 else (flip + (-1)**repeat * uncertainty)
                    trials.append(trial(gamma, shots, flip, uncertainty, failure, rng, true_flip))
                first = trials[0]
                records.append({'shots_per_setting_per_batch': shots, 'total_shots': 2*shots*pairs,
                                'first': first, 'first_lower_per_cell': first['lower']/cells,
                                'empirical_coverage': np.mean([entry['covered'] for entry in trials]),
                                'replicate_lower_per_cell': [entry['lower']/cells for entry in trials]})
            rows.append({'shape': shape, 'coupling': coupling, 'beta': beta, 'temperature': 1/beta,
                         'twist_pi_units': design['twist'], 'bilinears': pairs, 'cells': cells,
                         'exact_signed_per_cell': exact/cells, 'exact_gates_per_cell': max(0.,exact/cells),
                         'min_abs_covariance_eigenvalue': float(np.min(np.abs(eigenvalues))),
                         'misoccupation_per_cell': float(np.sum(1-np.abs(eigenvalues))/(4*cells)),
                         'gamma_upper': gamma[np.triu_indices(len(gamma),1)].tolist(), 'readout': records})
            print(shape, beta, round(exact/cells, 5), [round(entry['first_lower_per_cell'],5) for entry in records])
        for mesh in design['chern_meshes']:
            twists.extend(twist_chern(tuple(design['chern_shape']), coupling, design['chern_beta'], mesh))
    output = {'mode': mode, 'design': design, 'pointwise_failure_probability': failure,
              'rows': rows, 'chern': twists, 'passed': True}
    assert any(entry['first_lower_per_cell'] > 0 for row in rows for entry in row['readout'])
    (OUTPUT / f'thermal_natural_noise_{mode}.json').write_text(json.dumps(output, indent=2, allow_nan=False), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'full'))
    with threadpool_limits(limits=1):
        run(parser.parse_args().mode)
