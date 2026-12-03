import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from matching_energy import optimal_matching


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results' / 'energy'
SIGMA = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def lattice_check(blocks, length):
    kernel = np.zeros((2*length**2, 2*length**2), complex)
    internal = [0., 0.]
    between = 0.
    for (horizontal, vertical), block in blocks.items():
        for row, col in itertools.product(range(2), repeat=2):
            weight = max(abs(block[row, col].real), abs(block[row, col].imag))
            if row == col:
                internal[row] = max(internal[row], weight)
            else:
                between = max(between, weight)
        for row, col in itertools.product(range(length), repeat=2):
            first = 2*(length*row+col)
            second = 2*(length*((row+horizontal) % length)+(col+vertical) % length)
            kernel[first:first+2, second:second+2] += block
            if (horizontal, vertical) != (0, 0):
                kernel[second:second+2, first:first+2] += block.conj().T
    real = np.block([[kernel.imag, kernel.real], [-kernel.real, kernel.imag]])
    predicted = -max(2*between, sum(internal))/2
    computed = optimal_matching(real)/length**2
    assert abs(predicted-computed) < 1e-11
    return dict(branch='interorbital' if 2*between >= sum(internal) else 'internal',
                per_cell=predicted, matching_residual=abs(predicted-computed))


def doubled_example(length):
    scale = .27
    majorana = {(0, 0): (1.8*SIGMA[1]).imag,
                (1, 0): (-1j*(-.5*SIGMA[1]-.5j*scale*SIGMA[0])).real,
                (0, 1): (-1j*(-.5*SIGMA[1]-.5j*scale*SIGMA[2])).real}
    electron = {offset: 1j*block for offset, block in majorana.items()}
    data = lattice_check(electron, length)
    axis = 2*np.pi*np.arange(length)/length
    horizontal, vertical = np.meshgrid(axis, axis, indexing='ij')
    field = 1.8-np.cos(horizontal)-np.cos(vertical)
    energy = np.sqrt(field**2+scale**2*(np.sin(horizontal)**2+np.sin(vertical)**2))
    dimer_excess = float(np.mean(energy-field))
    direct_excess = data['per_cell'] + energy.mean()
    majorana_kernel = np.zeros((2*length**2, 2*length**2))
    for (horizontal_step, vertical_step), block in majorana.items():
        for row, col in itertools.product(range(length), repeat=2):
            first = 2*(row*length+col)
            second = 2*(((row+horizontal_step) % length)*length+(col+vertical_step) % length)
            majorana_kernel[first:first+2, second:second+2] += block
            if (horizontal_step, vertical_step) != (0, 0):
                majorana_kernel[second:second+2, first:first+2] -= block.T
    mode_ground = -np.abs(np.linalg.eigvalsh(1j*majorana_kernel)).sum()/4
    majorana_excess = (optimal_matching(majorana_kernel)-mode_ground)/length**2
    residual = abs(2*majorana_excess-direct_excess)
    assert max(abs(dimer_excess-direct_excess), residual) < 1e-12 and direct_excess > 0
    return dict(electron_excess=direct_excess, majorana_excess=majorana_excess,
                factor_two_residual=residual)


def main(mode):
    small = mode == 'smoke'
    if not small:
        assert json.loads((OUTPUT/'charged_range_smoke.json').read_text())['passed']
    length = 4 if small else 8
    generator = np.random.default_rng(72491)
    def coefficients():
        return .035*(generator.normal(size=(2, 2))+1j*generator.normal(size=(2, 2)))
    variants = ('onsite', 'displaced_real', 'displaced_imaginary', 'internal_chain')
    rows = []
    with threadpool_limits(limits=1):
        for index in range(4 if small else 16):
            onsite = coefficients()
            blocks = {(0, 0): onsite+onsite.conj().T, (1, 0): coefficients(), (0, 1): coefficients()}
            if not small and index % 2:
                blocks.update({(1, -1): coefficients(), (2, 0): coefficients()})
            variant = variants[index % len(variants)]
            if variant == 'onsite':
                blocks[0, 0] += np.diag([-1., .8])
            elif variant == 'internal_chain':
                blocks[1, 0][0, 0] += .9j
                blocks[0, 1][1, 1] += 1.1
            else:
                blocks[1, 0][1, 0] += 1j if variant.endswith('imaginary') else 1.
            rows.append(dict(variant=variant, **lattice_check(blocks, length)))
        example = doubled_example(length)
    assert {row['branch'] for row in rows} == {'internal', 'interorbital'}
    record = dict(passed=True, mode=mode, side=length, cases=rows, doubled_axial=example)
    (OUTPUT/f'charged_range_{mode}.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(mode, len(rows), max(row['matching_residual'] for row in rows), example)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Check the charged matching formula against unrestricted maximum-weight matching.')
    parser.add_argument('mode', choices=('smoke','full'))
    main(parser.parse_args().mode)
