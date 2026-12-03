import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from matching_energy import optimal_matching, product, stabilizer_vertices, symplectic


OUTPUT = Path(__file__).resolve().parents[1] / 'results' / 'energy'
QUBITS = 4
RING = ((0, 1), (1, 2), (2, 3), (3, 0))


def multiply(first, second):
    left, left_sign = first
    right, right_sign = second
    return left ^ right, left_sign * right_sign * product(left, right, QUBITS)


def matrix(label, sign):
    columns = np.arange(2**QUBITS)
    bit_mask = 2**QUBITS-1
    flip, phase = label & bit_mask, label >> QUBITS
    result = np.zeros((len(columns), len(columns)), complex)
    result[columns ^ flip, columns] = [sign * 1j**((flip & phase).bit_count()) * (-1)**((int(index) & phase).bit_count()) for index in columns]
    return result


def representations():
    incidence = [[index for index, pair in enumerate(RING) if site in pair] for site in range(QUBITS)]
    number_parities = [(sum(1 << index for index in entries) << QUBITS, 1) for entries in incidence]
    edges = []
    for index, (first, second) in enumerate(RING):
        phase = sum(1 << prior for site in (first, second) for prior in incidence[site] if prior < index)
        edges.append(((1 << index) | (phase << QUBITS), 1))
    loop = (0, 1)
    for edge in edges:
        loop = multiply(loop, edge)
    loop_matrix = matrix(*loop)
    assert np.allclose(loop_matrix, loop_matrix.conj().T)
    spectrum, frame = np.linalg.eigh(loop_matrix)
    physical_frame = frame[:, spectrum > 0]
    assert physical_frame.shape == (16, 8)
    majoranas = []
    for site in range(QUBITS):
        prefix = (1 << site) - 1
        majoranas.extend((((1 << site) | (prefix << QUBITS), 1),
                          ((1 << site) | ((prefix | (1 << site)) << QUBITS), 1)))
    pairs = [(2*site, 2*site+1) for site in range(QUBITS)]
    physical = [(label, -sign) for label, sign in number_parities]
    for edge, (first, second) in zip(edges, RING):
        for first_type, second_type in itertools.product(range(2), repeat=2):
            pairs.append((2*first+first_type, 2*second+second_type))
            term = edge[0], -1j**(first_type+second_type)
            if first_type:
                term = multiply(term, number_parities[first])
            if second_type:
                term = multiply(term, number_parities[second])
            assert abs(term[1].imag) == 0
            physical.append((term[0], term[1].real))
    occupations = []
    for first, second in pairs:
        label, sign = multiply(majoranas[first], majoranas[second])
        occupations.append(matrix(label, sign*1j))
    for index, (label, sign) in enumerate(physical):
        assert abs(sign) == 1 and symplectic(label, loop[0], QUBITS) == 0
        for prior, (earlier, _) in enumerate(physical[:index]):
            assert symplectic(label, earlier, QUBITS) == (len(set(pairs[index]) & set(pairs[prior])) == 1)
    return pairs, physical, np.array(occupations), physical_frame


def main(mode):
    small = mode == 'smoke'
    if not small:
        assert json.loads((OUTPUT/'local_encoding_smoke.json').read_text())['passed']
    pairs, physical, logical_operators, frame = representations()
    physical_operators = np.array([matrix(*term) for term in physical])
    logical_frame = np.eye(2**QUBITS)[:, [index for index in range(2**QUBITS) if index.bit_count() % 2 == 0]]
    generator = np.random.default_rng(65231)
    trials = 2 if small else 32
    with threadpool_limits(limits=1):
        signatures = np.stack([np.diag(term).real for term in physical_operators], axis=1) if small else stabilizer_vertices(QUBITS, physical)
        worst_residual = 0.
        smallest_slack = float('inf')
        for _ in range(trials):
            weights = generator.normal(size=len(pairs))
            kernel = np.zeros((2*QUBITS, 2*QUBITS))
            for (first, second), weight in zip(pairs, weights):
                kernel[first, second] = weight
                kernel[second, first] = -weight
            fermion = logical_frame.conj().T @ (np.tensordot(weights, logical_operators, axes=1)/2) @ logical_frame
            encoded = frame.conj().T @ (np.tensordot(weights, physical_operators, axes=1)/2) @ frame
            residual = np.max(abs(np.linalg.eigvalsh(encoded) - np.linalg.eigvalsh(fermion)))
            slack = (signatures @ weights).min()/2 - optimal_matching(kernel)
            assert residual < 2e-12 and slack >= -2e-12
            worst_residual = max(worst_residual, float(residual))
            smallest_slack = min(smallest_slack, float(slack))
    result = dict(mode=mode, passed=True, physical_qubits=QUBITS, fermion_modes=4, parity_sector='even', loop_sector=1,
                  terms=len(pairs), physical_stabilizer_states=len(signatures), hamiltonians=trials,
                  spectrum_max_residual=worst_residual, physical_stabilizer_min_slack=smallest_slack)
    (OUTPUT/f'local_encoding_{mode}.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(mode, 'physical stabilizers', len(signatures), 'max spectral residual', worst_residual)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test local Pauli representatives on a square with a loop constraint.')
    parser.add_argument('mode', choices=('smoke', 'full'))
    main(parser.parse_args().mode)
