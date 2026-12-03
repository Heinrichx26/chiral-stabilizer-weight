import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import scipy.linalg as la

from chiral_resources import PAULI, stabilizers, tensor


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results' / 'energy'


def check(size, repeats):
    states = stabilizers(size)
    occupations = np.array([index.bit_count() for index in range(2**size)])
    charge = np.diag(occupations)
    signs = [tensor([PAULI[3] if bit else PAULI[0] for bit in bits])
             for bits in itertools.product((0, 1), repeat=size)]
    phases = np.stack([sign.diagonal() for sign in signs])
    overlaps = np.abs(states**2 @ phases.T)
    selected = np.argmax(overlaps, axis=1)
    assert min(np.max(overlaps, axis=1)) > 1-1e-11
    rng = np.random.default_rng(1217+size)
    conjugation_residual, symmetry_residual = 0., 0.
    for _ in range(repeats):
        circuit = np.eye(2**size, dtype=complex)
        for edge in range(size-1):
            seed = rng.normal(size=(2, 2)) + 1j*rng.normal(size=(2, 2))
            mixing = la.expm(1j*(seed + seed.conj().T))
            local = la.block_diag(np.exp(1j*rng.uniform()), mixing, np.exp(1j*rng.uniform()))
            embedded = np.kron(np.kron(np.eye(2**edge), local), np.eye(2**(size-2-edge)))
            circuit = embedded @ circuit
        dressed = states @ circuit.T
        for index, sign in enumerate(signs):
            chosen = dressed[selected == index]
            if not len(chosen):
                continue
            witness = circuit.conj() @ sign @ circuit.conj().T
            transformed = chosen @ witness.T
            fidelity = np.abs(np.sum(chosen*transformed, axis=1))**2
            conjugation_residual = max(conjugation_residual, float(np.max(abs(1-fidelity))))
            symmetry_residual = max(symmetry_residual, float(la.norm(charge@witness-witness@charge, 2)))
    assert conjugation_residual < 2e-12 and symmetry_residual < 2e-12
    return dict(qubits=size, states=len(states), local_circuits=repeats,
                conjugate_state_fidelity_residual=conjugation_residual, charge_commutator_norm=symmetry_residual)


def main(mode):
    if mode == 'full':
        assert json.loads((RESULTS/'hall_dressing_smoke.json').read_text())['passed']
    record = check(2 if mode == 'smoke' else 3, 2 if mode == 'smoke' else 16)
    (RESULTS/f'hall_dressing_{mode}.json').write_text(json.dumps(dict(mode=mode, passed=True, check=record), indent=2), encoding='utf8')
    print(mode, record)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Verify charge conservation and conjugation after a spatially varying local circuit.')
    parser.add_argument('mode', choices=('smoke', 'full'))
    main(parser.parse_args().mode)
