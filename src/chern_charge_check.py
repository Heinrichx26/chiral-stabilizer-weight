import argparse
import json
from pathlib import Path

import numpy as np

from gaussian_chern import PAULI_X, PAULI_Y, PAULI_Z, plaquette_chern


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results' / 'energy'
PAULIS = np.stack((PAULI_X, PAULI_Y, PAULI_Z))
KAPPA = (1 - 1 / np.sqrt(2)) / (18 * np.pi)


def packed_centers(charge):
    representatives = [(row, col) for row in range(-2, 3) for col in range(-2, 3)
                       if row > 0 or (row == 0 and col > 0)]
    centers = [(0, 0)] if charge % 2 else []
    for row, col in representatives[:charge // 2]:
        centers.extend(((row, col), (-row, -col)))
    return np.asarray(centers) * (2 * np.pi / 5)


def wrap(momentum):
    return (momentum + np.pi) % (2 * np.pi) - np.pi


def finite_band(charge, mesh, cutoff, semiaxes):
    axis = 2 * np.pi * np.arange(mesh) / mesh
    horizontal, vertical = np.meshgrid(axis, axis, indexing='ij')
    direction = np.zeros((mesh, mesh, 3))
    direction[..., 1] = 1
    covered = np.zeros((mesh, mesh), dtype=bool)
    for center_x, center_y in packed_centers(charge):
        local_x = wrap(horizontal - center_x) / semiaxes[0]
        local_y = wrap(vertical - center_y) / semiaxes[1]
        squared = local_x ** 2 + local_y ** 2
        inside = squared < 1
        assert not np.any(inside & covered)
        covered |= inside
        radius_sq = squared[inside]
        bump = np.exp(1 - 1 / (1 - radius_sq))
        denominator = radius_sq + bump ** 2
        direction[inside] = np.stack((2 * bump * local_x[inside], radius_sq - bump ** 2,
                                      2 * bump * local_y[inside]), axis=-1) / denominator[:, None]
    frequencies = np.rint(np.fft.fftfreq(mesh) * mesh)
    freq_x, freq_y = np.meshgrid(frequencies, frequencies, indexing='ij')
    coefficients = np.fft.fft2(direction, axes=(0, 1)) / mesh ** 2
    coefficients[np.maximum(np.abs(freq_x), np.abs(freq_y)) > cutoff] = 0
    kernel = -1j * np.einsum('...a,aij->...ij', coefficients, PAULIS)
    assert np.max(np.abs(kernel.imag)) < 1e-12
    onsite = abs(kernel[0, 0, 0, 1])
    kernel[0, 0] = 0
    assert onsite > np.max(np.abs(kernel))
    def field(multiplier):
        return np.fft.ifft2(coefficients * multiplier, axes=(0, 1)).real * mesh ** 2
    band = field(1)
    derivatives = [field(1j * freq[..., None]) for freq in (freq_x, freq_y)]
    energies = np.linalg.norm(band, axis=-1)
    unit = band / energies[..., None]
    gradients = [(derivative - np.sum(unit * derivative, axis=-1)[..., None] * unit) / energies[..., None]
                 for derivative in derivatives]
    jacobian = np.cross(*gradients)
    curvature = -np.pi * np.mean(np.sum(unit * jacobian, axis=-1))
    subtracted = -np.pi * np.mean(np.sum((unit - [0, 1, 0]) * jacobian, axis=-1))
    matrix = np.einsum('...a,aij->...ij', band, PAULIS)
    link_charge = plaquette_chern(np.linalg.eigh(matrix)[1][..., 0])
    speeds = [float(np.max(np.linalg.norm(derivative, axis=-1))) for derivative in derivatives]
    deficit = float((np.mean(energies) - onsite) / 2)
    smooth_cost = float(np.mean(1 - direction[..., 1]) / 2)
    assert abs(abs(link_charge) - charge) < 1e-10
    assert max(abs(curvature - link_charge), abs(subtracted - curvature)) < .015 * charge
    assert np.min(energies) > .85 and abs(deficit / smooth_cost - 1) < .08
    assert deficit > KAPPA * charge * np.min(energies) ** 3 / np.prod(speeds)
    return dict(charge=charge, link_chern=link_charge, curvature=curvature,
                subtracted_curvature=subtracted, sampled_gap=float(np.min(energies)),
                sampled_derivative=speeds, onsite_weight=float(onsite),
                max_intercell_weight=float(np.max(np.abs(kernel))),
                finite_cost=deficit, smooth_cost=smooth_cost), unit, gradients


def mixed_rows(unit, gradients):
    mesh = len(unit)
    rotation = np.array([[0, 1, 1, 1], [-1, 0, 1, -1], [-1, -1, 0, 1], [-1, 1, -1, 0]]) / np.sqrt(3)
    assert np.allclose(rotation @ rotation, -np.eye(4))
    projector = np.zeros((mesh, mesh, 6, 6), dtype=complex)
    projector[..., :2, :2] = (np.eye(2) - np.einsum('...a,aij->...ij', unit, PAULIS)) / 2
    projector[..., 2:, 2:] = (np.eye(4) + 1j * rotation) / 2
    axis = 2 * np.pi * np.arange(mesh) / mesh
    horizontal, vertical = np.meshgrid(axis, axis, indexing='ij')
    phase = np.exp(1j * (2 * horizontal - vertical))
    displaced = projector.copy()
    displaced[..., 0, 1:] *= phase[..., None]
    displaced[..., 1:, 0] *= phase.conj()[..., None]
    correlations = np.fft.fft2(-1j * (2 * displaced - np.eye(6)), axes=(0, 1)) / mesh ** 2
    assert np.max(abs(correlations.imag)) < 1e-11
    row_max = abs(correlations).max(axis=(0, 1, 3))
    row_loss = float(np.sum(1 - row_max))
    assert np.sum(row_max > 1 / np.sqrt(2)) == 2
    partner = np.unravel_index(np.argmax(abs(correlations[:, :, 0, 1])), (mesh, mesh))
    assert partner == (2, mesh - 1)
    constant = np.zeros((6, 6), dtype=complex)
    constant[:2, :2] = (np.eye(2) - PAULI_Y) / 2
    constant[2:, 2:] = np.eye(4) / 2
    for index in (2, 4):
        sign = np.sign(rotation[index-2, index-1])
        constant[index, index+1] = .5j * sign
        constant[index+1, index] = -.5j * sign
    difference = projector - constant
    squared_distance = float(np.mean(np.sum(abs(difference) ** 2, axis=(-2, -1))))
    assert squared_distance <= row_loss / (2 * (1 - 1 / np.sqrt(2)))
    derivative_x, derivative_y = [-np.einsum('...a,aij->...ij', component, PAULIS) / 2 for component in gradients]
    commutator = derivative_x @ derivative_y - derivative_y @ derivative_x
    global_zero = 2 * np.pi * abs(np.mean(np.einsum('ij,...ji->...', constant[:2, :2], commutator)))
    assert global_zero < .015
    return dict(strong_rows=2, completed_rows=4, displacement=[2, -1],
                squared_distance=squared_distance, row_loss=row_loss,
                constant_curvature_integral_residual=float(global_zero))


def run(mode):
    if mode == 'full':
        assert json.loads((OUTPUT / 'chern_charge_smoke.json').read_text())['passed']
    mesh, cutoff = (100, 22) if mode == 'smoke' else (240, 44)
    charges = (1, 2) if mode == 'smoke' else (1, 2, 3, 4, 6, 8, 9)
    semiaxes = (.54, .43)
    rows = []
    for charge in charges:
        row, unit, gradients = finite_band(charge, mesh, cutoff, semiaxes)
        if charge == 1:
            projector_test = mixed_rows(unit, gradients)
        rows.append(row)
    relative = max(abs(row['finite_cost'] / rows[0]['finite_cost'] / row['charge'] - 1) for row in rows)
    assert relative < .015
    result = dict(mode=mode, passed=True, mesh=mesh, cutoff=cutoff, semiaxes=semiaxes,
                  rows=rows, scaled_cost_relative_spread=relative, mixed_projector=projector_test)
    path = OUTPUT / f'chern_charge_{mode}.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2), encoding='utf-8')
    temporary.replace(path)
    print(mode, 'charges', list(charges), 'largest fractional departure', relative)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Check Chern multiplicity, dimer energies and the relative curvature integral.')
    parser.add_argument('mode', choices=('smoke', 'full'))
    run(parser.parse_args().mode)
