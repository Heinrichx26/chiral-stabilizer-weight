import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.special import j0, j1

from chern_pair_audit import audit, audit_intracell_multiband, audit_lift, audit_optimal_internal_matching
from gaussian_chern import PAULI_X, PAULI_Y, PAULI_Z, plaquette_chern


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results' / 'energy'
DESIGN = ROOT / 'data' / 'energy' / 'chern_constant_design.json'
GOLDEN = (1 + math.sqrt(5)) / 2
LOWER = 1 / (2 * math.pi * GOLDEN**2)
UPPER = (math.pi**2 - 4) / (8 * math.pi)


def sine_multipliers(degree):
    envelope = math.sqrt(2 / (degree + 2)) * np.sin(np.arange(1, degree + 2) * math.pi / (degree + 2))
    multipliers = np.correlate(envelope, envelope, mode='full')
    assert abs(multipliers[degree] - 1) < 3e-15
    assert abs(multipliers[degree + 1] - math.cos(math.pi / (degree + 2))) < 3e-15
    return multipliers


def radial_moments(arguments, order):
    nodes, weights = leggauss(order)
    nodes, weights = (1 + nodes) / 2, weights / 2
    longitudinal = weights * nodes * (1 + np.cos(math.pi * nodes))
    transverse = weights * nodes * np.sin(math.pi * nodes)
    moments = []
    for start in range(0, len(arguments), 512):
        phases = arguments[start:start + 512, None] * nodes
        moments.append(np.stack((np.sum(j0(phases) * longitudinal, axis=1),
                                 np.sum(j1(phases) * transverse, axis=1))))
    return np.concatenate(moments, axis=1)


def cone_coefficients(radius, degree, order):
    frequencies = np.arange(-degree, degree + 1)
    horizontal, vertical = np.meshgrid(frequencies, frequencies, indexing='ij')
    squared, inverse = np.unique(horizontal**2 + vertical**2, return_inverse=True)
    lengths = np.sqrt(squared)
    arguments = radius * lengths
    moments = radial_moments(arguments, order)
    refinement = float(np.max(np.abs(moments - radial_moments(arguments, order + 16))))
    assert refinement < 2e-13
    multipliers = sine_multipliers(degree)
    prefactor = radius**2 / (2 * math.pi) * np.outer(multipliers, multipliers)
    inverse = inverse.reshape(horizontal.shape)
    longitudinal = -prefactor * moments[0][inverse]
    longitudinal[degree, degree] += 1
    transverse = -1j * prefactor * (moments[1] / np.maximum(1, lengths))[inverse]
    coefficients = np.stack((horizontal * transverse, longitudinal, vertical * transverse))
    return frequencies, coefficients, refinement


def real_field(coefficients, frequencies, mesh, derivative=None):
    indices = frequencies % mesh
    assert len(np.unique(indices)) == len(indices)
    amplitudes = coefficients
    if derivative == 0:
        amplitudes = amplitudes * (1j * frequencies[:, None])
    if derivative == 1:
        amplitudes = amplitudes * (1j * frequencies[None, :])
    padded = np.zeros((mesh, mesh), dtype=complex)
    padded[np.ix_(indices, indices)] = amplitudes
    values = np.fft.ifft2(padded) * mesh**2
    assert abs(values.imag).max() < 2e-12
    return values.real.copy()


def cone_row(radius, degree, mesh, order, include_origin=True, symmetric_pairs=()):
    frequencies, coefficients, refinement = cone_coefficients(radius, degree, order)
    centers = [(0., 0.)] if include_origin else []
    for center_x, center_y in symmetric_pairs:
        centers.extend(((center_x, center_y), (-center_x, -center_y)))
    charge = len(centers)
    assert charge > 0
    distances = [np.linalg.norm((np.subtract(first, second) + math.pi) % (2 * math.pi) - math.pi)
                 for index, first in enumerate(centers) for second in centers[index + 1:]]
    assert all(distance > 2 * radius for distance in distances)
    if symmetric_pairs:
        structure = float(include_origin) + sum(2 * np.cos(frequencies[:, None] * center_x + frequencies[None, :] * center_y)
                                                for center_x, center_y in symmetric_pairs)
        coefficients[1, degree, degree] -= 1
        coefficients *= structure
        coefficients[1, degree, degree] += 1
    direction = np.stack([real_field(component, frequencies, mesh) for component in coefficients], axis=-1)
    energy = np.linalg.norm(direction, axis=-1)
    stride = max(1, mesh // 128)
    reduced = direction[::stride, ::stride]
    bloch = sum(reduced[..., axis, None, None] * pauli for axis, pauli in enumerate((PAULI_X, PAULI_Y, PAULI_Z)))
    eigenvectors = np.linalg.eigh(bloch)[1][..., 0]
    degree_mesh = plaquette_chern(eigenvectors)
    slopes = []
    for axis in range(2):
        squares = sum(real_field(component, frequencies, mesh, axis)**2 for component in coefficients)
        slopes.append(math.sqrt(float(squares.max())))
    onsite = float(coefficients[1, degree, degree].real)
    nonlocal_weight = np.maximum.reduce([np.abs(coefficients[0] + sign * 1j * coefficients[1]) for sign in (-1, 1)] + [np.abs(coefficients[2])])
    nonlocal_weight[degree, degree] = 0
    second = float(nonlocal_weight.max())
    gap_floor = 1 - math.pi**4 / radius**2 * math.sin(math.pi / (2 * (degree + 2)))**2
    assert gap_floor > 0 and energy.min() >= gap_floor - 2e-13
    assert max(slopes) <= math.pi / radius + 1e-10 and abs(degree_mesh + charge) < 1e-9
    assert second <= charge * radius**2 / (2 * math.pi) + 1e-12 and onsite > second
    cost = (energy.mean() - onsite) / 2
    coarser = (energy[::2, ::2].mean() - onsite) / 2
    sampled = cost * math.prod(slopes) / (charge * energy.min()**3)
    velocity_floor = gap_floor * math.pi / radius
    projected_lower = UPPER - math.pi * (1 - gap_floor) / 8
    density_floor = charge * (radius / math.pi)**2 * max(0., projected_lower)
    normalized_floor = max(1 / (2 * math.pi), gap_floor**2 * projected_lower)
    assert charge * radius**2 < math.pi and min(slopes) >= velocity_floor - 1e-10
    assert cost >= density_floor - 1e-12 and sampled >= normalized_floor - 1e-10
    assert cost > 0 and cost <= charge * radius**2 * UPPER / math.pi**2 + 1e-12
    assert abs(cost - coarser) < charge * 1e-8 and LOWER <= sampled <= UPPER / gap_floor**3 + 1e-8
    return dict(radius=radius, range_in_each_coordinate=degree, mesh=mesh, chern_mesh_side=len(reduced),
                disk_centers=centers, number_of_majorana_orbitals=2, target_abs_chern=charge,
                minimum_center_distance=float(min(distances)) if distances else None,
                occupied_chern_sampled=degree_mesh, radial_moment_refinement_max=refinement,
                onsite_weight=onsite, other_weight_max=second, energy_cost_grid=float(cost),
                energy_density_quadrature_change=float(abs(cost - coarser)), gap_sampled=float(energy.min()),
                gap_analytic_lower=gap_floor, velocity_sampled=slopes, velocity_analytic_upper=math.pi / radius,
                velocity_analytic_lower=velocity_floor, energy_cost_analytic_lower=density_floor,
                normalized_sampled=float(sampled), normalized_analytic_lower=normalized_floor,
                normalized_analytic_upper=UPPER / gap_floor**3)


def benchmark_models():
    archive = json.loads((OUTPUT / 'projector_bands_full.json').read_text(encoding='utf8'))
    assert archive['passed']
    results = []
    for model in archive['models']:
        gap = model['gap_interval'][0]
        gradient_product = math.prod(model['projector_slope_upper'])
        floor = 2 * gap / (8 * math.pi * GOLDEN**2 * gradient_product)
        intracell_floor = 2 * gap / (8 * math.pi * gradient_product)
        assert floor < intracell_floor < model['cost_interval'][0]
        results.append(dict(model=model['model'], majorana_abs_chern=2, gap_lower=gap,
                            projector_slope_upper=model['projector_slope_upper'], new_floor=floor,
                            old_floor=model['projection_floor'], fraction_using_cost_upper=floor / model['cost_interval'][1],
                            intracell_matching_floor=intracell_floor,
                            intracell_fraction_using_cost_upper=intracell_floor / model['cost_interval'][1]))
    return results


def run(mode):
    if mode == 'full':
        assert json.loads((OUTPUT / 'chern_constant_smoke.json').read_text(encoding='utf8'))['passed']
    design = json.loads(DESIGN.read_text(encoding='utf8'))[mode]
    quadrature, _ = quad(lambda radius: radius * (1 + math.cos(math.pi * radius)), 0, 1)
    assert abs(quadrature * math.pi / 4 - UPPER) < 1e-14
    records = [cone_row(radius, degree, mesh, design['radial_nodes']) for radius, degree, mesh in design['cones']]
    packed = [cone_row(radius, degree, mesh, design['radial_nodes'], include_origin, symmetric_pairs)
              for radius, degree, mesh, include_origin, symmetric_pairs in design['packed_cones']]
    diagnostics = [audit(name, design['audit_mesh']) for name in design['audit_cases']]
    small_gap_lower = 1 / (4 * math.pi)
    result = dict(mode=mode, passed=True, analytic_lower=LOWER, analytic_upper=UPPER,
                  upper_over_lower=UPPER / LOWER, fixed_charge_small_gap_lower=small_gap_lower,
                  small_gap_ratio=UPPER / small_gap_lower, finite_range=records, two_orbital_multiple_charges=packed,
                  pair_identity_tests=diagnostics, supercell_test=audit_lift(24 if mode == 'smoke' else 48),
                  optimal_internal_matching=[audit_optimal_internal_matching(side) for side in design['matching_tori']],
                  two_band_intracell_lower=1 / (2 * math.pi), any_band_intracell_lower=1 / (2 * math.pi),
                  intracell_ratio=UPPER * 2 * math.pi, intracell_multiband=audit_intracell_multiband(design['intracell_mesh']),
                  benchmark_models=benchmark_models())
    target = OUTPUT / f'chern_constant_{mode}.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf8')
    temporary.replace(target)
    for record in records:
        print(record['radius'], record['range_in_each_coordinate'], record['normalized_sampled'], record['normalized_analytic_upper'])
    for record in packed:
        print('two orbitals:', record['occupied_chern_sampled'], record['normalized_sampled'], record['normalized_analytic_upper'])
    print(mode, 'universal bracket:', LOWER, UPPER, 'ratio:', UPPER / LOWER)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test finite-range Chern textures against analytic cost bounds.')
    parser.add_argument('mode', choices=('smoke', 'full'))
    run(parser.parse_args().mode)
