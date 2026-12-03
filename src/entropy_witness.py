import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from hubbard_cluster import hopping, sector_basis, sector_matrix


OUTPUT = Path(__file__).resolve().parents[1] / 'results' / 'energy'


def renyi(vector):
    labels = np.arange(len(vector))
    signs = np.array([[1-2*(int(first & second).bit_count() % 2) for first in labels]
                      for second in labels], dtype=np.float64)
    amplitudes = vector.conj() * vector[labels ^ labels[:, None]]
    spectrum = amplitudes @ signs
    norm = np.sum(abs(spectrum)**2) / len(vector)
    assert abs(norm-1) < 2e-12
    return -math.log(np.sum(abs(spectrum)**4) / len(vector))


def check_family(kinetic, states, basis_index, qubits, probabilities):
    energies, frame = eigh(kinetic)
    ground = frame[:, 0].astype(complex)
    stabilizer = np.zeros(len(states), complex)
    stabilizer[np.flatnonzero(states == basis_index)[0]] = 1
    ground_energy = energies[0]
    threshold = float(np.vdot(stabilizer, kinetic @ stabilizer).real)
    overlap = np.vdot(stabilizer, ground)
    phase = 1j*np.exp(-1j*np.angle(overlap))
    rows = []
    for probability in probabilities:
        state = math.sqrt(probability)*stabilizer + phase*math.sqrt(1-probability)*ground
        assert abs(np.vdot(state,state)-1) < 2e-12
        energy = float(np.vdot(state, kinetic @ state).real)
        assert abs(energy-probability*threshold-(1-probability)*ground_energy) < 2e-12
        full = np.zeros(2**qubits, complex)
        full[states] = state
        entropy = renyi(full)
        ceiling = -4*math.log(probability)
        assert entropy <= ceiling+2e-12
        rows.append(dict(stabilizer_weight=probability, energy=energy, m2=entropy, ceiling=ceiling))
    return rows


def main(mode):
    if mode == 'full':
        assert json.loads((OUTPUT/'entropy_witness_smoke.json').read_text())['passed']
    toy = -np.array([[1,1],[1,-1]], float) / math.sqrt(2)
    result = dict(mode=mode, passed=True, one_qubit=check_family(toy, np.arange(2), 0, 1, [.2,.5,.9]))
    if mode == 'full':
        bare, _ = sector_matrix(hopping((2,2), (np.pi,np.pi)), 4)
        states, _, _ = sector_basis(8, 4)
        result['four_cells'] = check_family(bare, states, 0x55, 8, [.1,.25,.5,.75,.9])
        low = math.log(6/5)
        reference = json.loads((OUTPUT/'geometry_resources_full.json').read_text())['renyi']
        width = 2*math.sqrt(3)
        cap = 1-reference['deficit']/width
        assert abs(-math.log1p(-cap*(1-cap))-low) < 1e-12
        assert 0 < reference['floor'] < low < reference['m2']
        result['ground_lower'] = low
        result['ground_fraction'] = low/reference['m2']
    (OUTPUT/f'entropy_witness_{mode}.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(mode, 'entropy checks passed', result.get('ground_lower'), result.get('ground_fraction'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Verify finite energy and stabilizer Renyi entropy on coherent superpositions.')
    parser.add_argument('mode', choices=('smoke','full'))
    main(parser.parse_args().mode)
