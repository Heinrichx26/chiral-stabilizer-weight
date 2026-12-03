import argparse
import json
import math
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from matching_energy import optimal_matching


OUTPUT = Path(__file__).resolve().parents[1]/'results'/'energy'
IDENTITY = np.eye(2)
PAULI_X = np.array([[0., 1.], [1., 0.]])
PAULI_Y = np.array([[0., -1j], [1j, 0.]])
PAULI_Z = np.diag([1., -1.])
REVERSAL = np.kron(IDENTITY, 1j*PAULI_Y)
GENERATORS = np.array([np.kron(PAULI_X, PAULI_Z), np.kron(PAULI_Y, IDENTITY),
                       np.kron(PAULI_Z, IDENTITY), np.kron(PAULI_X, PAULI_X)])


def mixed_model(mesh, mass, coupling):
    momenta = np.arange(mesh)*2*np.pi/mesh
    first, second = np.meshgrid(momenta, momenta, indexing='ij')
    coefficients = np.stack([np.sin(first), np.sin(second), np.cos(first)+np.cos(second)-mass,
                             coupling*np.sin(second)*np.cos(first)], axis=-1)
    energy = np.linalg.norm(coefficients, axis=-1)
    bloch = coefficients @ GENERATORS.reshape(4, 16)
    bloch = bloch.reshape(mesh, mesh, 4, 4)
    negative = (-np.arange(mesh)) % mesh
    symmetry_error = np.max(abs(REVERSAL @ bloch.conj() @ REVERSAL.conj().T-bloch[negative][:, negative]))
    assert symmetry_error < 3e-14 and np.allclose(np.linalg.eigvalsh(bloch)[..., 2], energy)
    flattened = bloch/energy[..., None, None]
    transform = np.fft.ifft2(flattened, axes=(0, 1))
    row_weight = np.maximum(abs(transform.real), abs(transform.imag)).max(axis=(0, 1, 3))
    flat_row_cost = .5*np.sum(1-row_weight)
    axes = np.eye(4)[None, None]-flattened
    occupied = axes/2
    reference = (np.eye(4)+GENERATORS[2])/2
    integrated = np.mean(np.sum(abs(occupied-reference)**2, axis=(-2, -1)))
    node = np.linalg.norm(occupied[0, 0]-reference, ord=2)
    assert abs(node-1) < 1e-13
    if np.min(row_weight) > 1/np.sqrt(2):
        assert abs(flat_row_cost-integrated) < 1e-12
    gap_floor = min(mass, 2-mass)
    assert abs(energy.min()-gap_floor) < 1e-13
    slopes = np.full(2, math.sqrt(1+coupling**2)/(2*gap_floor))
    operator_space = np.eye(4)
    commutators = np.vstack([np.kron(operator_space, generator)-np.kron(generator.T, operator_space)
                             for generator in GENERATORS[:4 if coupling else 3]])
    commutant_dimension = 16-int(np.linalg.matrix_rank(commutators))
    assert (commutant_dimension == 1) == bool(coupling)
    geometric = min((1-1/math.sqrt(2))/2, .25*np.minimum(1, 1/(10*np.pi*slopes)).prod())
    assert flat_row_cost >= geometric
    return dict(mesh=mesh, mass=mass, spin_mixing=coupling, gap_floor=gap_floor,
                derivative_ceilings=slopes.tolist(), commutant_dimension=commutant_dimension, min_row_weight=float(row_weight.min()),
                flat_row_cost=float(flat_row_cost), node_norm=float(node),
                norm_square_integral=float(integrated), symmetry_error=float(symmetry_error),
                theorem_energy_floor=float(gap_floor*geometric), bulk_mesh_excess=float(2*(energy.mean()-mass)))


def finite_matching(side, mass, coupling):
    cells = side**2
    translations = np.arange(cells).reshape(side, side)
    matrix = np.kron(np.eye(cells), -mass*GENERATORS[2])
    hoppings = (((1, 0), (GENERATORS[2]-1j*GENERATORS[0])/2),
                ((0, 1), (GENERATORS[2]-1j*GENERATORS[1])/2),
                ((1, 1), -1j*coupling*GENERATORS[3]/4), ((-1, 1), -1j*coupling*GENERATORS[3]/4))
    for (first, second), bond in hoppings:
        neighbor = np.roll(translations, (-first, -second), axis=(0, 1)).ravel()
        shift = np.eye(cells)[neighbor]
        forward = np.kron(shift, bond)
        matrix = matrix+forward+forward.conj().T
    kernel = np.block([[matrix.imag, matrix.real], [-matrix.real, matrix.imag]])
    threshold = optimal_matching(kernel)/cells
    excess = threshold-np.minimum(0, np.linalg.eigvalsh(matrix)).sum()/cells
    prediction = mixed_model(side, mass, coupling)['bulk_mesh_excess']
    assert abs(threshold+2*mass) < 2e-12 and abs(excess-prediction) < 2e-12
    return dict(side=side, mass=mass, spin_mixing=coupling, threshold=float(threshold), excess=float(excess))


def translated_dimer():
    spin_up, spin_down = np.eye(2)
    worst = 0.
    for momentum in np.linspace(-np.pi, np.pi, 29):
        phase = np.exp(1j*momentum)
        flat = np.kron(np.array([[0, phase], [phase.conjugate(), 0]]), IDENTITY)
        orbit = np.array([1., -phase.conjugate()])/np.sqrt(2)
        first = np.kron(orbit, spin_up)
        second = REVERSAL @ np.kron(orbit.conjugate(), spin_up).conj()
        pair = np.column_stack([first, second])
        assert np.allclose(second, -np.kron(orbit, spin_down))
        worst = max(worst, float(np.max(abs(pair @ pair.conj().T-(np.eye(4)-flat)/2))))
    assert worst < 2e-15
    return worst


def main(mode):
    if mode == 'full':
        assert json.loads((OUTPUT/'kramers_check_smoke.json').read_text())['passed']
    mesh = 16 if mode == 'smoke' else 96
    couplings = (0., .7) if mode == 'smoke' else (0., .25, .5, .7, 1.)
    with threadpool_limits(limits=1):
        models = [mixed_model(mesh, mass, coupling) for mass in (1., 1.9) for coupling in couplings]
        matches = [finite_matching(4 if mode == 'smoke' else 6, mass, .7) for mass in (1., 1.9)]
    assert min(row['min_row_weight'] for row in models) < 1/np.sqrt(2) < max(row['min_row_weight'] for row in models)
    record = dict(mode=mode, passed=True, models=models, finite=matches, dimer_frame_error=translated_dimer())
    (OUTPUT/f'kramers_check_{mode}.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(mode, len(models), 'Kramers bands, both row cases and translated Kramers frame verified')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Check the energy bounds in a spin-mixed quantum spin Hall model.')
    parser.add_argument('mode', choices=('smoke', 'full'))
    main(parser.parse_args().mode)
