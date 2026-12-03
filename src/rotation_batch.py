import argparse
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


OUTPUT = Path(__file__).resolve().parents[1]/'results'/'energy'


def test_batch(copies, delta):
    exponents = np.array(list(itertools.product((0,1),repeat=copies)))
    weights = exponents.sum(axis=1)
    columns = [list(exponents.T)]+[[] for _ in range(copies.bit_length())]
    compressed = 0
    for place, bits in enumerate(columns):
        while len(bits)>=3:
            first,second,third=bits.pop(),bits.pop(),bits.pop()
            bits.append(first^second^third)
            columns[place+1].append(third^((first^third)&(second^third)))
            compressed+=1
    tally=sum(sum(bits)*(1<<place) for place,bits in enumerate(columns))
    assert compressed<=copies and np.array_equal(tally,weights)
    phases = np.exp(1j*delta*weights)
    direct = np.exp(1j*np.array([delta])).ravel()[0]**weights
    assert np.max(abs(phases-direct)) < 1e-13
    rotations=np.array([[1.,0.],[0.,np.exp(1j*delta)]])
    unitary=rotations
    for _ in range(copies-1):
        unitary=np.kron(unitary,rotations)
    assert np.max(np.abs(np.diag(unitary)-phases))<1e-13


def check_and():
    hadamard = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    phase = np.diag([1, 1j])
    branches = [[], []]
    for first, second in itertools.product((0, 1), repeat=2):
        powers = [target - (first ^ target) - (second ^ target) + (first ^ second ^ target)
                  for target in (0, 1)]
        computed = phase @ hadamard @ np.diag(np.exp(.25j*np.pi*np.array(powers))) @ hadamard[:, 0]
        assert np.allclose(computed, np.eye(2)[:, first & second], rtol=0, atol=1e-14)
        for outcome, amplitude in enumerate(hadamard @ computed):
            branches[outcome].append(amplitude * (-1)**(outcome*(first & second)))
    error = float(np.max(np.abs(np.array(branches) - 1/np.sqrt(2))))
    assert error < 1e-14
    return error


def check_weight_erase(copies, angle):
    words = np.asarray(list(itertools.product((0, 1), repeat=copies)), dtype=np.int8)
    columns = [list(words.T)]+[[] for _ in range(copies.bit_length()+1)]
    history = []
    for place, bits in enumerate(columns):
        while len(bits) >= 2:
            first, second = bits.pop(), bits.pop()
            third = bits.pop() if bits else np.zeros(len(words), dtype=np.int8)
            upper, lower = first ^ third, second ^ third
            carry = (upper & lower) ^ third
            total = first ^ second ^ third
            bits.append(total)
            columns[place+1].append(carry)
            history.append((first, second, third, upper, lower, carry, total))
    integer = sum(bits[0]*2**place for place, bits in enumerate(columns) if bits)
    phase = np.exp(1j*angle*integer)
    expected = np.exp(1j*angle*words.sum(axis=1))
    assert len(history) <= copies+copies.bit_length()
    worst = 0.
    for record in itertools.product((0, 1), repeat=len(history)):
        branch = phase.copy()
        for (first, second, third, upper, lower, carry, total), outcome in zip(reversed(history), record):
            assert not np.any(total ^ first ^ second ^ third)
            stored = carry ^ third
            measured = np.where(stored*outcome, -1., 1.)/np.sqrt(2)
            correction = np.where(upper*lower*outcome, -1., 1.)
            branch *= measured*correction
        worst = max(worst, float(np.max(abs(branch-expected*2**(-len(history)/2)))))
    assert worst < 2e-14
    return worst


def check_butterflies(stages):
    pauli_x = np.array([[0, 1], [1, 0]])
    pauli_y = np.array([[0, -1j], [1j, 0]])
    left, right = np.kron(pauli_x, pauli_y), np.kron(pauli_y, pauli_x)
    cosine, sine = np.cos(np.pi/8), np.sin(np.pi/8)
    mixing = (cosine*np.eye(4)-1j*sine*left) @ (cosine*np.eye(4)+1j*sine*right)
    worst = 0.
    for length in (2**index for index in range(1, stages+1)):
        for position in range(length//2):
            twiddle = np.exp(-2j*np.pi*position/length)
            actual = mixing @ np.diag([1, -twiddle, 1, -twiddle])
            target = np.zeros((4, 4), dtype=complex)
            target[0, 0], target[3, 3] = 1, -twiddle
            target[np.ix_([2, 1], [2, 1])] = np.array([[1, twiddle], [1, -twiddle]])/np.sqrt(2)
            worst = max(worst, float(np.max(abs(actual-target))))
    width = 2**min(stages, 6)
    digits = int(math.log2(width))
    permutation = [int(format(index, f'0{digits}b')[::-1], 2) for index in range(width)]
    transform = np.eye(width, dtype=complex)[permutation]
    for level in range(1, digits+1):
        length = 2**level
        for start in range(0, width, length):
            for position in range(length//2):
                top, bottom = start+position, start+position+length//2
                first = transform[top].copy()
                second = np.exp(-2j*np.pi*position/length)*transform[bottom]
                transform[top], transform[bottom] = (first+second)/np.sqrt(2), (first-second)/np.sqrt(2)
    exact = np.exp(-2j*np.pi*np.outer(np.arange(width), np.arange(width))/width)/np.sqrt(width)
    fourier_error = float(np.max(abs(transform-exact)))
    assert max(worst, fourier_error) < 2e-14
    return worst, fourier_error


def block_energy(side):
    angles = 2*np.pi*np.arange(side)/side
    offsets = 1-np.cos(angles)
    dispersion = np.sqrt(1+2*np.outer(offsets, offsets))
    mass = 1-offsets[:, None]-offsets
    return float((1-1/side)*dispersion.mean()-np.mean(mass/dispersion)/side-1)


def check_open_block(side):
    from hubbard_cluster import hopping
    matrix = hopping((side, side), (0., 0.))
    spectrum, frame = np.linalg.eigh(matrix)
    project = frame[:, spectrum < 0] @ frame[:, spectrum < 0].conj().T
    positions = np.stack(np.unravel_index(np.arange(side**2), (side, side)), axis=1).repeat(2, axis=0)
    interior = (np.abs(positions[:, None]-positions).max(axis=2) <= 1)
    reference = -np.sum(matrix*interior*project.T).real/side**2-1
    assert abs(reference-block_energy(side)) < 2e-13
    return float(abs(reference-block_energy(side)))


def stage_costs(stages):
    results = []
    for level in range(1, stages+1):
        length = 2**level
        costs = [0 if (4*index) % length == 0 else 1 if (8*index) % length == 0 else 4
                 for index in range(length//2)]
        results.append(2+Fraction(sum(costs), len(costs)))
    return results


def main(mode):
    if mode=='full':
        assert json.loads((OUTPUT/'rotation_batch_smoke.json').read_text())['passed']
    for copies in range(1, (5 if mode=='smoke' else 9)):
        for angle in (.019, np.pi/4, -1.32):
            test_batch(copies,angle)
    side = 256
    and_error = check_and()
    erase_error = max(check_weight_erase(copies, angle) for copies in ((3, 4) if mode=='smoke' else (3, 4, 6, 7, 8))
                      for angle in (.37, -1.13))
    butterfly_error, fourier_error = check_butterflies(3 if mode == 'smoke' else 8)
    energy_error = check_open_block(4 if mode == 'smoke' else 6)
    pi_upper = Fraction(355, 113)
    minimum_energy = Fraction('1.624110')-2*pi_upper**2/(3*side**2)
    maximum_polarization = Fraction('-0.48415658')+32*pi_upper**2/(3*side**2)
    margin = (1-Fraction(1, side))*minimum_energy-maximum_polarization/side-1
    synthesis_error = Fraction(1, 100000)
    target = Fraction('0.6193666')
    assert block_energy(side) >= float(margin) and margin-6*synthesis_error > target
    if mode == 'full':
        ground = json.loads((OUTPUT/'band_mass_full.json').read_text())
        geometry = json.loads((OUTPUT/'geometry_resources_full.json').read_text())
        assert ground['mass_one_cost_micro'][0] >= 624110 and geometry['intervals']['moment'][1] <= -.48415658
    stages = stage_costs(int(math.log2(side)))
    upper = 8+2*sum(stages)
    assert upper == Fraction(2375, 32)
    lengths = [2**level for level in range(1, int(math.log2(side))+1)]
    rotation_stages = [2+Fraction(sum((4*index) % length != 0 for index in range(length//2)), length//2) for length in lengths]
    rotation_upper = 2+2*sum(rotation_stages)
    assert rotation_upper == Fraction(1409,32)
    square = json.loads((OUTPUT / f'projector_bands_{mode}.json').read_text())['models'][0]
    cost_ceiling = Fraction(json.loads((OUTPUT / f'band_mass_{mode}.json').read_text())['mass_one_cost_micro'][1],10**6)
    projector_count = 2*(Fraction(str(square['flat_floor']))-cost_ceiling+target)
    result = dict(mode=mode, passed=True, side=side, energy_target=float(target),
                  temporary_and_branch_error=and_error, phased_weight_erase_error=erase_error, butterfly_error=butterfly_error,
                  fourier_matrix_error=fourier_error, open_block_energy_error=energy_error,
                  ideal_block_margin_floor=math.floor(1e8*margin)/1e8, ideal_block_margin_sample=block_energy(side),
                  synthesized_margin_floor=math.floor(1e8*(margin-6*synthesis_error))/1e8,
                  stage_costs=list(map(float, stages)), initialization_t_density=8,
                  asymptotic_t_upper=float(upper), exact_upper=str(upper), arbitrary_rotation_upper=float(rotation_upper),
                  rotation_stages=list(map(float,rotation_stages)), projector_count_floor=math.floor(1e6*projector_count)/1e6)
    (OUTPUT/f'rotation_batch_{mode}.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(mode, result['ideal_block_margin_floor'],result['asymptotic_t_upper'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Verify parallel equal-angle rotations through reversible Hamming weight.')
    parser.add_argument('mode',choices=('smoke','full'))
    main(parser.parse_args().mode)
