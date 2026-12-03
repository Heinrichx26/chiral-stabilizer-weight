import argparse
import json
import math
from pathlib import Path

import numpy as np
from mpmath import iv

from matching_energy import optimal_matching


OUTPUT = Path(__file__).resolve().parents[1] / 'results' / 'energy'


def real_space(mass, side=4):
    cells = side**2
    onsite = np.diag([1, -1])
    matrices = (np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]))
    charged = np.kron(np.eye(cells), -mass * onsite).astype(complex)
    for site in range(cells):
        for axis, matrix in enumerate(matrices):
            coordinate = list(divmod(site, side))
            coordinate[axis] = (coordinate[axis] + 1) % side
            neighbor = side*coordinate[0] + coordinate[1]
            left, right = slice(2*site, 2*site+2), slice(2*neighbor, 2*neighbor+2)
            hop = (onsite - 1j * matrix) / 2
            charged[left, right] += hop
            charged[right, left] += hop.conj().T
    majorana = np.block([[charged.imag, charged.real], [-charged.real, charged.imag]])
    return optimal_matching(majorana) / cells


def main(mode):
    small = mode == 'smoke'
    if not small:
        assert json.loads((OUTPUT/'band_mass_smoke.json').read_text())['passed']
    side = 48 if small else 768
    grid = np.cos(np.pi * (2 * np.arange(side//2) + 1) / side)
    sum_cos = grid[:, None] + grid
    product = 2 * grid[:, None] * grid
    rows = []
    for mass in np.linspace(.25, 2.75, 11 if small else 201):
        gap = min(mass, abs(2 - mass))
        threshold = -max(mass, .5)
        energy = np.sqrt(2 + product - 2 * mass * sum_cos + mass**2)
        cost = float(energy.mean()) + threshold
        error = min(2*np.pi/side, (1 + 1/gap) * np.pi**2/(3*side**2)) if gap else 2*np.pi/side
        charge = 2 if mass < 2 else 0
        lower_bound = (1 - np.sqrt(.5)) / (18*np.pi) * charge * gap**3
        assert cost - error > lower_bound
        rows.append(dict(mass=mass, cost=cost, quadrature_remainder=error, chern_bound=lower_bound))
    assert max(abs(real_space(mass) + max(mass, .5)) for mass in (.25, .5, 1., 2.5)) < 1e-12
    iv.dps = 25
    cells = [1-iv.cos(iv.pi*(2*index+1)/side) for index in range(side//2)]
    total = sum(iv.sqrt(1 + 2 * left * right) * (1 if first == second else 2)
                for first, left in enumerate(cells) for second, right in enumerate(cells[:first+1]))
    error = 2 * iv.pi**2 / (3 * side**2)
    point = total / (side//2)**2 - 1 + iv.mpf([-1, 1])*error
    enclosure = [math.floor(float(point.a)*10**6)-1, math.ceil(float(point.b)*10**6)+1]
    rec = dict(passed=True, mode=mode, mesh=side, unit='electron cell, J=1', rows=rows,
               mass_one_cost_micro=enclosure)
    (OUTPUT/f'band_mass_{mode}.json').write_text(json.dumps(rec, indent=2), encoding='utf-8')
    print(mode, 'm=1 cost enclosure in 1e-6 J', enclosure)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compare the matching cost and the Chern bound across band inversion.')
    parser.add_argument('mode', choices=('smoke', 'full'))
    main(parser.parse_args().mode)
