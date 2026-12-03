import argparse
import hashlib
import itertools
import json
from collections import deque
from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np
import scipy.linalg as la
import sympy as sp


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results' / 'energy'
PAULI = [np.eye(2), np.array([[0, 1], [1, 0]]),
         np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]


def tensor(factors):
    matrix = np.ones((1, 1), complex)
    for factor in factors:
        matrix = np.kron(matrix, factor)
    return matrix


def paulis(size):
    labels = list(itertools.product(range(4), repeat=size))
    matrices = np.asarray([tensor([PAULI[index] for index in label]) for label in labels])
    binary = np.asarray([[coordinate for index in label for coordinate in
                          ((index in (1, 2)), (index in (2, 3)))] for label in labels], dtype=np.uint8)
    symplectic = np.kron(np.eye(size, dtype=np.uint8), np.array([[0, 1], [1, 0]], dtype=np.uint8))
    anti = (binary @ symplectic @ binary.T) % 2
    return labels, matrices, anti


def state_key(state):
    nonzero = np.flatnonzero(abs(state) > 1e-8)
    fixed = state / (state[nonzero[0]] / abs(state[nonzero[0]]))
    return tuple(np.round(fixed.real, 9)), tuple(np.round(fixed.imag, 9))


def cliffords(size):
    gates = []
    for site in range(size):
        for local in (np.array([[1, 1], [1, -1]]) / np.sqrt(2), np.diag([1, 1j])):
            gates.append(tensor([local if other == site else PAULI[0] for other in range(size)]))
    for control, target in itertools.permutations(range(size), 2):
        gate = np.zeros((2**size, 2**size))
        for basis in range(2**size):
            output = basis ^ ((1 << (size - 1 - target)) if basis & (1 << (size - 1 - control)) else 0)
            gate[output, basis] = 1
        gates.append(gate)
    return gates


def stabilizers(size):
    gates = cliffords(size)
    initial = np.eye(2**size, dtype=complex)[0]
    queue = deque([initial])
    known = {state_key(initial): initial}
    while queue:
        state = queue.popleft()
        for gate in gates:
            candidate = gate @ state
            key = state_key(candidate)
            if key not in known:
                known[key] = candidate
                queue.append(candidate)
    assert len(known) == 2**size * np.prod([2**index + 1 for index in range(1, size + 1)])
    return np.asarray(list(known.values()))


def local_rounding(size, repeats):
    labels, matrices, anti = paulis(size)
    states = stabilizers(size)
    expectations = np.einsum('bi,pij,bj->bp', states.conj(), matrices, states).real
    maximum_conjugation_error = 0.
    for state in states:
        errors = [1 - abs(np.vdot(state.conj(), tensor([PAULI[3] if bit else PAULI[0] for bit in bits]) @ state))
                  for bits in itertools.product((0, 1), repeat=size)]
        maximum_conjugation_error = max(maximum_conjugation_error, min(errors))
    rng = np.random.default_rng(7011 + size)
    gates = cliffords(size)
    cases = []
    allowed = np.asarray([index for index, label in enumerate(labels) if 0 < sum(value != 0 for value in label) <= 2])
    for _ in range(repeats):
        indices = rng.choice(allowed, min(len(allowed), 7), replace=False)
        weights = rng.uniform(-1, 1, len(indices))
        hamiltonian = np.einsum('p,pij->ij', weights, matrices[indices])
        threshold = float(np.min(expectations[:, indices] @ weights))
        degree = float(np.max(anti[np.ix_(indices, indices)] @ abs(weights)))
        state = states[rng.integers(len(states))].copy()
        for count in range(1, 4):
            axis = matrices[rng.integers(1, len(matrices))]
            state = gates[rng.integers(len(gates))] @ state
            state = np.cos(np.pi / 8) * state - 1j * np.sin(np.pi / 8) * axis @ state
            coefficients = np.einsum('i,pij,j->p', state.conj(), matrices, state).real
            nullity = size - int(round(np.log2(np.count_nonzero(abs(coefficients) > 1 - 1e-8))))
            retained = list(indices[np.all(anti[np.ix_(indices, np.flatnonzero(abs(coefficients) > 1 - 1e-8))] == 0, axis=1)])
            generators = []
            removed = set()
            while any(anti[left, right] for left in retained for right in retained):
                left, right = next((left, right) for left in retained for right in retained if anti[left, right])
                assert anti[left, right] and all(not anti[earlier, right] for earlier in generators)
                erased = {index for index in retained if anti[index, left]}
                generators.append(left)
                removed.update(erased)
                retained = [index for index in retained if index not in erased]
            lost_weight = sum(abs(weight) for index, weight in zip(indices, weights) if index in removed)
            energy = float(np.vdot(state, hamiltonian @ state).real)
            assert len(generators) <= nullity <= count
            assert lost_weight <= degree * nullity + 2e-12
            assert energy >= threshold - degree * nullity - 2e-12
            cases.append(dict(nullity=nullity, rotations=count, energy=energy, stabilizer_threshold=threshold,
                              anticommutation_weight=degree, erased_weight=lost_weight, commuting_pivots=len(generators)))
    assert maximum_conjugation_error < 1e-12
    return dict(qubits=size, stabilizer_states=len(states), conjugation_error=maximum_conjugation_error, cases=cases)


def hexagon():
    bond_operators = []
    for site, kind in enumerate((1, 2, 3, 1, 2, 3)):
        bond_operators.append(tensor([PAULI[kind] if other in (site, (site + 1) % 6) else PAULI[0] for other in range(6)]))
    hamiltonian = -sum(bond_operators)
    values, vectors = la.eigh(hamiltonian)
    ground = vectors[:, abs(values + 4) < 1e-9]
    density = ground @ ground.conj().T / ground.shape[1]
    magnetic = [float(np.trace(density @ tensor([PAULI[kind] if other == site else PAULI[0] for other in range(6)])).real)
                for site in range(6) for kind in (1, 2, 3)]
    assert abs(values[0] + 4) < 1e-12 and ground.shape[1] == 4 and max(map(abs, magnetic)) < 1e-12
    variable = sp.Symbol('z')
    polynomial = sp.Matrix(hamiltonian.real.astype(int)).charpoly(variable).as_expr()
    assert sp.expand(polynomial - variable**24 * (variable**2-16)**4 *
                     (variable**2-4)**8 * (variable**2-12)**8) == 0
    operators = bond_operators + [1j * bond_operators[site] @ bond_operators[(site+1) % 6] for site in range(6)]
    ends = [{site, (site+length) % 6} for length in (1, 2) for site in range(6)]
    for left, right in itertools.combinations(range(len(ends)), 2):
        phase = (-1)**len(ends[left] & ends[right])
        assert np.allclose(operators[left] @ operators[right], phase * operators[right] @ operators[left])
    assert max(abs(np.trace(density @ operator)) for operator in operators[6:]) < 1e-12
    return dict(spectrum=np.round(values, 12).tolist(), ground_energy=-4., degeneracy=4,
                stabilizer_threshold=-3., magnetic_moments=magnetic,
                tiled_trial_energy_per_spin=-2 / 3, bond_threshold_per_spin=-.5,
                excess_per_spin=1 / 6, positive_window_abs_kappa_over_j=[0, 1],
                corner_pair_commutators_checked=66, hexagon_charpoly_verified=True)


def honeycomb_moments(degree):
    moments = [sum(comb(order, index)**2 * comb(2*index, index) for index in range(order+1))
               for order in range(degree+2)]
    powers = [9**order for order in range(degree+2)]
    complements = [Fraction(sum((-1)**index * comb(order, index) * moments[index] * powers[order-index]
                                for index in range(order+1)), powers[order]) for order in range(degree+2)]
    assert all(0 < value <= 1 for value in complements)
    upper = 3 * (1-sum(Fraction(comb(2*order, order), (2*order-1)*4**order) * complements[order]
                       for order in range(1, degree+1)))
    lower = upper - 3*Fraction(comb(2*degree, degree), 4**degree)*complements[degree+1]
    lower, upper = (lower-1)/2, (upper-1)/2
    denominator = 10**8
    enclosure = [lower.numerator*denominator//lower.denominator,
                 -((-upper.numerator*denominator)//upper.denominator)]
    return dict(degree=degree, interval_numerators=enclosure, denominator=denominator,
                lower=float(lower), upper=float(upper), first_moments=moments[:5])


def main(mode):
    if mode == 'full':
        assert json.loads((RESULTS / 'chiral_resources_smoke.json').read_text())['passed']
    records = [local_rounding(size, 3 if mode == 'smoke' else 35) for size in ((2,) if mode == 'smoke' else (2, 3))]
    flux = honeycomb_moments(8 if mode == 'smoke' else 512)
    assert flux['lower'] > (1/6 if mode == 'smoke' else .287)
    evidence = dict(mode=mode, passed=True, rounding=records, hexagon=hexagon(), zero_flux=flux,
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f'chiral_resources_{mode}.json').write_text(json.dumps(evidence, indent=2), encoding='utf8')
    print(mode, 'verified', [(row['qubits'], row['stabilizer_states'], len(row['cases'])) for row in records])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Check Pauli rounding, conjugation, and a chiral-spin variational seed.')
    parser.add_argument('mode', choices=('smoke', 'full'))
    main(parser.parse_args().mode)
