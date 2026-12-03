import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigvalsh
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

from hubbard_cluster import hopping, sector_basis, sector_matrix


OUTPUT = Path(__file__).resolve().parents[1] / 'results' / 'energy'


def main(mode):
    if mode == 'full':
        assert json.loads((OUTPUT / 'cluster_crossing_smoke.json').read_text())['passed']
    states, _, _ = sector_basis(8, 4)
    occupation = np.array([(int(state) & 0x55).bit_count() for state in states])
    bare, interaction = sector_matrix(hopping((2, 2), (0., 0.)), 4)
    assert np.all(bare[occupation[:, None] != occupation[None, :]] == 0)
    assert np.max(np.abs(bare.imag)) == 0 and np.all(bare.real == bare.real.astype(int))
    assert set(interaction) == {-1., 0., 1.}

    def levels(coupling, number):
        selected = occupation == number
        return eigvalsh(bare.real[np.ix_(selected, selected)] + np.diag(coupling * interaction[selected]))

    def difference(coupling):
        return levels(coupling, 3)[0] - levels(coupling, 4)[0]

    def inertia(numerator, epsilon):
        denominator = 100000
        signatures = []
        for number in range(5):
            selected = occupation == number
            block = (denominator * bare.real[np.ix_(selected, selected)].astype(int)).astype(object)
            diagonal = (numerator * interaction[selected].astype(int) + 4*denominator + numerator - epsilon)
            block += np.diag(diagonal).astype(object)
            previous = 1
            sign_changes = 0
            for offset in range(len(block)):
                pivot = block[offset, offset]
                assert pivot != 0
                sign_changes += (pivot > 0) != (previous > 0)
                rem = block[offset+1:, offset+1:]
                numerators = pivot * rem - np.outer(block[offset+1:, offset], block[offset, offset+1:])
                assert np.all(numerators % previous == 0)
                rem[:] = numerators // previous
                previous = pivot
            signatures.append(int(sign_changes))
        return signatures

    with threadpool_limits(limits=1):
        bracket = [3.25, 3.50] if mode == 'smoke' else [3.46410, 3.46411]
        assert difference(bracket[0]) < 0 < difference(bracket[1])
        root = brentq(difference, *bracket, xtol=1e-14)
        spectrum = np.sort(np.concatenate([levels(root, number) for number in range(5)]))
        assert abs(spectrum[1] - spectrum[0]) < 1e-12 and spectrum[2] - spectrum[1] > .1
        result = dict(mode=mode, passed=True, bracket=bracket, root=float(root),
                      sectors=[3, 4], next_gap=float(spectrum[2] - spectrum[1]),
                      differences=[float(difference(value)) for value in bracket])
        below = inertia(346410, 1)
        above = inertia(346411, 1)
        assert below == above == [0, 0, 0, 1, 1]
        if mode == 'full':
            wide = inertia(346410, 100000)
            assert wide == below
            result['exact_inertia'] = dict(denominator=100000, endpoint=346410,
                                           shift=100000, counts=wide)
        if mode == 'full':
            import sympy as sp

            selected = occupation == 3
            parameter = sp.symbols('u')
            kinetic = sp.Matrix(bare.real[np.ix_(selected, selected)].astype(int).tolist())
            onsite = sp.diag(*map(int, interaction[selected]))
            fourth = int(bare.real[occupation == 4, :][:, occupation == 4].item())
            fourth_slope = int(interaction[occupation == 4].item())
            shifted = kinetic + parameter * onsite - (fourth + parameter * fourth_slope) * sp.eye(kinetic.rows)
            values = [(value, shifted.subs(parameter, value).det(method='domain-ge')) for value in range(kinetic.rows+1)]
            polynomial = sp.factor(sp.interpolate(values, parameter))
            assert polynomial.subs(parameter, 2*sp.sqrt(3)).simplify() == 0
            assert abs(root - float(2*sp.sqrt(3))) < 1e-12
            result.update(determinant=str(polynomial), fully_polarized=[fourth, fourth_slope],
                          isolated_real_roots=int(sp.polys.polytools.count_roots(polynomial,
                              sp.Rational(str(bracket[0])), sp.Rational(str(bracket[1])))))
            assert result['isolated_real_roots'] == 1
    (OUTPUT / f'cluster_crossing_{mode}.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(mode, result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Resolve the zero-twist orbital-sector crossing on the four-cell torus.')
    parser.add_argument('mode', choices=('smoke', 'full'))
    main(parser.parse_args().mode)
