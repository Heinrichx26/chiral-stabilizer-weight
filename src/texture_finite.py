import argparse
import json
from fractions import Fraction
from math import isqrt
from pathlib import Path

import numpy as np
from scipy.signal import convolve2d

from gaussian_chern import PAULI_X, PAULI_Y, PAULI_Z, plaquette_chern


ROOT = Path(__file__).resolve().parents[1]
DENOMINATOR = 2 ** 20
DECIMALS = 10 ** 9


def modular_transform(matrix, prime, inverse):
    size = matrix.shape[-1]
    indices = np.arange(size)
    permutation = np.zeros(size, dtype=int)
    for bit in range(size.bit_length() - 1):
        permutation = 2 * permutation + ((indices >> bit) & 1)
    result = np.ascontiguousarray(matrix[..., permutation] % prime)
    block = 2
    while block <= size:
        root = pow(3, (prime - 1) // block, prime)
        if inverse:
            root = pow(root, -1, prime)
        factors = np.array([pow(root, exponent, prime) for exponent in range(block // 2)], dtype=np.int64)
        groups = result.reshape(result.shape[0], -1, block)
        first = groups[..., :block // 2].copy()
        second = (groups[..., block // 2:] * factors) % prime
        groups[..., :block // 2] = (first + second) % prime
        groups[..., block // 2:] = (first - second) % prime
        block *= 2
    return (result * pow(size, -1, prime)) % prime if inverse else result


def integer_convolution(left, right):
    if max(left.shape) <= 45:
        return convolve2d(left, right, mode='full')
    primes = (998244353, 469762049)
    height, width = (a + b - 1 for a, b in zip(left.shape, right.shape))
    side = 1 << (max(height, width) - 1).bit_length()
    bound = min(int(np.abs(left).sum()) * int(np.abs(right).max()),
                int(np.abs(right).sum()) * int(np.abs(left).max()))
    assert 2 * bound < primes[0] * primes[1]
    residues = []
    for prime in primes:
        assert (prime - 1) % side == 0
        def forward(values):
            storage = np.zeros((side, side), dtype=np.int64)
            storage[:values.shape[0], :values.shape[1]] = values
            return modular_transform(modular_transform(storage, prime, False).T, prime, False)
        first = forward(left)
        second = first if right is left else forward(right)
        product = (first * second) % prime
        output = modular_transform(modular_transform(product, prime, True).T, prime, True)
        residues.append(output[:height, :width])
    coefficient = ((residues[1] - residues[0]) * pow(primes[0], -1, primes[1])) % primes[1]
    combined = residues[0] + coefficient * primes[0]
    combined[combined > primes[0] * primes[1] // 2] -= primes[0] * primes[1]
    assert np.abs(combined).max() <= bound
    return combined


def smooth_vectors(width, size):
    periodic = 2 * np.pi * np.fft.fftfreq(size) / width
    horizontal, vertical = np.meshgrid(periodic, periodic, indexing='ij')
    square = horizontal**2 + vertical**2
    bump = np.zeros_like(square)
    interior = square < 1
    bump[interior] = np.exp(1 - 1 / (1 - square[interior]))
    divisor = square + bump**2
    return np.stack((2 * bump * horizontal / divisor, (square - bump**2) / divisor,
                     2 * bump * vertical / divisor), axis=-1)


def harmonics(width, cutoff, construction_grid):
    original = smooth_vectors(width, construction_grid)
    spectrum = np.fft.fft2(original, axes=(0, 1)) / construction_grid**2
    indices = np.arange(-cutoff, cutoff + 1)
    clipped = spectrum[np.ix_(indices % construction_grid, indices % construction_grid)]
    harmonics = []
    for component in range(3):
        mirrored = clipped[::-1, ::-1, component]
        raw = .5 * (clipped[..., component] + mirrored) if component == 1 else .5 * (clipped[..., component] - mirrored)
        real_values = raw.real if component == 1 else raw.imag
        numerators = np.rint(real_values * DENOMINATOR).astype(np.int64)
        symmetry = 1 if component == 1 else -1
        assert np.array_equal(numerators, symmetry * numerators[::-1, ::-1])
        harmonics.append(numerators)
    return np.array(harmonics)


def squared_dispersion(coefficients, cutoff):
    integer_bound = sum(sum(abs(int(value)) for value in component.flat)**2 for component in coefficients)
    assert integer_bound < np.iinfo(np.int64).max
    powers = np.array([integer_convolution(block, block) for block in coefficients])
    squared = powers[1] - powers[0] - powers[2]
    residual = squared.copy()
    residual[2 * cutoff, 2 * cutoff] -= DENOMINATOR**2
    scale_squared = DENOMINATOR**2
    coarse = (residual + DENOMINATOR // 2) // DENOMINATOR
    integer_bound = sum(abs(int(value)) for value in coarse.flat)**2
    assert integer_bound < np.iinfo(np.int64).max
    coarse_square = integer_convolution(coarse, coarse)
    deviation = sum(abs(int(value)) for value in (residual - coarse * DENOMINATOR).flat)
    sharp_square = sum(abs(int(value)) for value in coarse_square.flat)
    coarse_root = 1 + isqrt(sharp_square * DECIMALS**2 // scale_squared)
    uniform = Fraction(coarse_root, DECIMALS) + Fraction(deviation, scale_squared)
    assert 0 <= uniform < 1
    lower = 1 - uniform
    upper = 1 + uniform
    gap_lower_decimal = isqrt(lower.numerator * DECIMALS**2 // lower.denominator)
    gap_upper_decimal = 1 + isqrt(upper.numerator * DECIMALS**2 // upper.denominator)
    return squared, uniform, gap_lower_decimal, gap_upper_decimal


def excess_enclosure(squared, gap_lower, cutoff, onsite):
    scale_squared = DENOMINATOR**2
    mean_residual = int(squared[2 * cutoff, 2 * cutoff]) - scale_squared
    squared_error_moment = sum(int(value)**2 for value in squared.flat) - int(squared[2 * cutoff, 2 * cutoff])**2 + mean_residual**2
    mean_first_order = 1 + Fraction(mean_residual, 2 * scale_squared)
    minimum_energy = Fraction(gap_lower, DECIMALS)
    remainder = Fraction(squared_error_moment, scale_squared**2) / (8 * minimum_energy**3)
    lower = (mean_first_order - remainder - Fraction(onsite, DENOMINATOR)) / 2
    upper = (mean_first_order - Fraction(onsite, DENOMINATOR)) / 2
    assert 0 < lower <= upper
    return lower.numerator * DECIMALS // lower.denominator, -((-upper.numerator * DECIMALS) // upper.denominator)


def degree_enclosure(coefficients, cutoff, horizontal, vertical, gap_lower, gap_upper):
    gradient_square = 0
    jacobian_constant = 0
    for axis in range(3):
        first, second = (axis + 1) % 3, (axis + 2) % 3
        first_x, first_y = coefficients[first] * horizontal, coefficients[first] * vertical
        second_x, second_y = coefficients[second] * horizontal, coefficients[second] * vertical
        integer_bound = sum(abs(int(number)) for number in first_x.flat) * sum(abs(int(number)) for number in second_y.flat)
        integer_bound += sum(abs(int(number)) for number in first_y.flat) * sum(abs(int(number)) for number in second_x.flat)
        assert integer_bound < np.iinfo(np.int64).max
        exterior = integer_convolution(first_x, second_y) - integer_convolution(first_y, second_x)
        window = exterior[cutoff:3*cutoff+1, cutoff:3*cutoff+1]
        jacobian_constant += sum(int(left) * int(right) for left, right in zip(coefficients[axis, ::-1, ::-1].flat, window.flat))
        gradient_square += sum(int(weight) * int(value)**2 for weight, value in
                               zip((horizontal**2 + vertical**2).flat, coefficients[axis].flat))
    mean_jacobian = Fraction(jacobian_constant, DENOMINATOR**3)
    mean_gradient = Fraction(gradient_square, DENOMINATOR**2)
    minimum, maximum = Fraction(gap_lower, DECIMALS), Fraction(gap_upper, DECIMALS)
    correction = max(1/minimum**3 - 1, 1-1/maximum**3) * maximum * mean_gradient / 2
    products = [bound * scale for bound in (mean_jacobian-correction, mean_jacobian+correction)
                for scale in (Fraction(333, 106), Fraction(355, 113))]
    lower, upper = min(products), max(products)
    integers = [integer for integer in range(lower.numerator//lower.denominator, upper.numerator//upper.denominator+1)
                if lower <= integer <= upper]
    assert integers == [1]
    return [lower.numerator*DECIMALS//lower.denominator/DECIMALS,
            -((-upper.numerator*DECIMALS)//upper.denominator)/DECIMALS]


def evaluate(coefficients, cutoff, grid):
    frequencies = np.arange(-cutoff, cutoff + 1)
    horizontal, vertical = np.meshgrid(frequencies, frequencies, indexing='ij')
    kernel = coefficients.transpose(1, 2, 0).astype(complex) / DENOMINATOR
    kernel[..., [0, 2]] *= 1j
    index = np.ix_(frequencies % grid, frequencies % grid)
    def moments(weights):
        storage = np.zeros((grid, grid, 3), complex)
        storage[index] = kernel * weights[..., None]
        transform = np.fft.ifft2(storage, axes=(0, 1)) * grid**2
        assert np.max(abs(transform.imag)) < 4e-12
        return transform.real
    axes = moments(np.ones_like(horizontal))
    matrix = axes[..., 0, None, None] * PAULI_X + axes[..., 1, None, None] * PAULI_Y + axes[..., 2, None, None] * PAULI_Z
    _, eigvecs = np.linalg.eigh(matrix)
    chern = plaquette_chern(eigvecs[..., 0])
    energy = np.linalg.norm(axes, axis=-1)
    speed = max(float(np.max(np.linalg.norm(moments(1j * wave), axis=-1))) for wave in (horizontal, vertical))
    return axes, chern, speed, float(energy.min()), float(energy.mean())


def finite_case(width, cutoff, construction_grid, check_grid):
    coefficients = harmonics(width, cutoff, construction_grid)
    squared, residual, gap_lower, gap_upper = squared_dispersion(coefficients, cutoff)
    horizontal, vertical = np.meshgrid(np.arange(-cutoff, cutoff+1), np.arange(-cutoff, cutoff+1), indexing='ij')
    odd, even, diagonal = coefficients
    onsite = abs(int(even[cutoff, cutoff]))
    magnitudes = np.maximum.reduce([abs(diagonal), abs(odd-even), abs(odd+even)])
    magnitudes[cutoff, cutoff] = 0
    offsite = int(magnitudes.max())
    assert onsite > offsite
    energy_low, energy_high = excess_enclosure(squared, gap_lower, cutoff, onsite)
    inversions = [int((even * (1-2*((first*horizontal+second*vertical)%2))).sum())
                  for first, second in ((0, 0), (1, 0), (0, 1), (1, 1))]
    assert all(value != 0 for value in inversions) and sum(value < 0 for value in inversions) % 2 == 1
    degree_bounds = degree_enclosure(coefficients, cutoff, horizontal, vertical, gap_lower, gap_upper)
    speed_upper_numerator = max(sum(int(value) for value in (abs(wave) * np.abs(coefficients).sum(axis=0)).flat)
                                for wave in (horizontal, vertical))
    speed_origin_square = max(sum(sum(int(value) for value in (wave * component).flat)**2
                                  for component in (odd, diagonal)) for wave in (horizontal, vertical))
    speed_lower = isqrt(speed_origin_square * DECIMALS**2 // DENOMINATOR**2) / DECIMALS
    axes, chern, speed, gap, energy_mean = evaluate(coefficients, cutoff, check_grid)
    smooth_error = float(np.max(np.linalg.norm(axes - smooth_vectors(width, check_grid), axis=-1)))
    native_excess = (energy_mean - onsite/DENOMINATOR)/2
    assert abs(chern + 1) < 1e-10 and speed_lower <= speed <= speed_upper_numerator/DENOMINATOR
    assert gap_lower / DECIMALS <= gap <= gap_upper / DECIMALS
    assert energy_low / DECIMALS <= native_excess <= energy_high / DECIMALS
    return dict(width=width, chebyshev_range=cutoff, construction_grid=construction_grid, evaluation_grid=check_grid,
                gap_lower=gap_lower/DECIMALS, upper_bound_all_positive_energies=gap_upper/DECIMALS,
                squared_dispersion_uniform_residual=str(residual),
                gap_mesh=gap, velocity_mesh=speed, velocity_certified_lower=speed_lower,
                velocity_certified_upper=speed_upper_numerator/DENOMINATOR,
                exact_inversion_y_numerators=inversions, degree_certified_interval=degree_bounds,
                lower_band_chern_certified=-1, chern_mesh=chern,
                max_offsite_weight=offsite/DENOMINATOR, stabilizer_energy_per_cell_exact=-onsite/(2*DENOMINATOR),
                excess_certified_interval=[energy_low/DECIMALS, energy_high/DECIMALS],
                excess_mesh=native_excess, smooth_operator_difference_mesh=smooth_error), coefficients


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'full'))
    mode = parser.parse_args().mode
    if mode == 'smoke':
        generator = np.random.default_rng(610)
        first, second = generator.integers(-1500, 1500, (2, 47, 47))
        assert np.array_equal(integer_convolution(first, second), convolve2d(first, second, mode='full'))
    else:
        assert (ROOT/'results'/'energy'/'finite_smoke.json').is_file()
    cases = [(1., 16)] if mode == 'smoke' else [(1.4, 12), (1., 16), (.75, 20), (.5, 28), (.38, 36), (.24, 62), (.12, 126)]
    construction_grid, check_grid = (128, 96) if mode == 'smoke' else (384, 288)
    saved, arrays = [], {}
    for index, (width, cutoff) in enumerate(cases):
        if cutoff > 36:
            construction_grid, check_grid = 768, 512
        result, coefficients = finite_case(width, cutoff, construction_grid, check_grid)
        saved.append(result)
        arrays[f'model_{index}'] = coefficients
        print(width, cutoff, result['gap_lower'], result['velocity_mesh'], result['chern_mesh'], result['excess_certified_interval'])
    directory = ROOT/'data'/'energy'
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory/f'finite_coefficients_{mode}.npz', **arrays)
    record = dict(coefficient_denominator=DENOMINATOR, interval_decimal_unit=1/DECIMALS, rows=saved)
    (ROOT/'results'/'energy'/f'finite_{mode}.json').write_text(json.dumps(record, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
