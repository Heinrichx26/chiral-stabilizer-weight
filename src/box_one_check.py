import argparse
import json
from pathlib import Path

import numpy as np

from gaussian_chern import PAULI_X, PAULI_Y, PAULI_Z, plaquette_chern


OUTPUT = Path(__file__).resolve().parents[1] / 'results' / 'energy'


def diagonal_family(epsilon, coupling, side, degree_side):
    mass = epsilon**(2/3)

    def fields(momenta):
        cosine_loss = 1 - np.cos(momenta)
        longitudinal = (cosine_loss[:, None] + cosine_loss
                        + coupling * cosine_loss[:, None]*cosine_loss - mass)
        transverse = mass * np.sin(momenta)
        energy = np.sqrt(longitudinal**2 + transverse[:, None]**2 + transverse**2)
        return transverse, longitudinal, energy

    def cost(mesh):
        momenta = (np.arange(mesh) + .5)*np.pi/mesh
        transverse, longitudinal, energy = fields(momenta)
        exterior = longitudinal > 0
        integrand = energy - longitudinal
        numerator = transverse[:, None]**2 + transverse**2
        integrand[exterior] = numerator[exterior]/(energy[exterior] + longitudinal[exterior])
        return float(integrand.mean()/2)

    actual = cost(side)
    coarse = cost(side//2)
    relative_change = abs(actual - coarse)/actual
    assert relative_change < .004
    transverse, longitudinal, energy = fields(np.arange(degree_side)*2*np.pi/degree_side)
    matrix = (transverse[:, None, None, None]*PAULI_X + longitudinal[..., None, None]*PAULI_Y
              + transverse[None, :, None, None]*PAULI_Z)
    occupied = np.linalg.eigh(matrix)[1][..., 0]
    charge = plaquette_chern(occupied)
    assert abs(abs(charge) - 1) < 1e-10
    onsite = 2 + coupling - mass
    other_edges = [(1+coupling+mass)/2, coupling/4, mass/2]
    assert onsite > max(other_edges)
    return dict(epsilon=epsilon, diagonal_coefficient=coupling/4, quadrant_mesh=side,
                excess=actual, quadrature_change_fraction=relative_change, chern=charge,
                cost_over_epsilon_four_thirds=actual / epsilon**(4/3))


def slice_check(repetitions, generator):
    mesh = 64
    momenta = np.arange(mesh)*2*np.pi/mesh
    horizontal, vertical = np.meshgrid(momenta, momenta, indexing='ij')
    frequencies = range(-1, 2)
    worst = 0.
    for _ in range(repetitions):
        polynomial = sum((generator.normal()+1j*generator.normal()) * np.exp(1j*(first*horizontal+second*vertical))
                         for first in frequencies for second in frequencies)
        for displacement in [(x, y) for x in frequencies for y in frequencies]:
            shifted = np.exp(-1j*(displacement[0]*horizontal+displacement[1]*vertical))*polynomial
            spectrum = np.fft.fft2(shifted)/mesh**2
            transverse = np.fft.fft2(shifted.imag)/mesh**2
            longitudinal = np.fft.fft2(shifted.real)/mesh**2
            for axis, offset in enumerate(displacement):
                wave = (np.fft.fftfreq(mesh)*mesh).reshape((-1, 1) if axis == 0 else (1, -1))
                if offset:
                    residual = np.where(wave*offset < 0, spectrum-2j*transverse, 0)
                else:
                    residual = np.where(abs(wave) > 1, longitudinal, 0)
                worst = max(worst, float(abs(residual).max()))
    assert worst < 2e-13
    return worst


def main(mode):
    small = mode == 'smoke'
    if not small:
        assert json.loads((OUTPUT/'box_one_smoke.json').read_text())['passed']
    exponents = (4,) if small else (4, 6, 8, 10, 12)
    couplings = (.5,) if small else (.25, 1., 2.)
    rows = [diagonal_family(2.**-exponent, coupling, 96 if small else 512, 32 if small else 192)
            for coupling in couplings for exponent in exponents]
    residual = slice_check(1 if small else 48, np.random.default_rng(610000))
    result = dict(mode=mode, passed=True, rows=rows, max_slice_residual=residual,
                  interpretation='Numerical checks of finite examples and Fourier identities; the uniform exponent follows from the strip proof.')
    (OUTPUT/f'box_one_{mode}.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(mode, len(rows), 'diagonal families/parameters;', 'maximum slice residual', residual)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Check the range-one diagonal constructions and displaced Fourier supports.')
    parser.add_argument('mode', choices=('smoke', 'full'))
    main(parser.parse_args().mode)
