import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results' / 'energy'


def family_parameters(power, epsilon):
    if power == 1:
        mass = epsilon ** (2 / 3)
        return mass, mass
    mass = epsilon * np.sqrt(1 + abs(np.log(epsilon)))
    return mass, epsilon / mass ** 0.25


def density(power, epsilon, side):
    mass, transverse = family_parameters(power, epsilon)
    momenta = np.linspace(-np.pi, np.pi, side)
    kx, ky = np.meshgrid(momenta, momenta, indexing='xy')
    ell = 2 - np.cos(kx) - np.cos(ky)
    field = np.stack([transverse * np.sin(kx), ell ** power - mass, transverse * np.sin(ky)])
    norm = np.linalg.norm(field, axis=0)
    local = 0.5 * (norm - field[1])
    cell = (2 * np.pi / (side - 1)) ** 2 / (4 * np.pi ** 2)
    return {
        'power': power, 'epsilon': epsilon, 'mass': mass, 'transverse': transverse,
        'side': side, 'gap_on_grid': float(norm.min()),
        'excess_riemann': float(local[:-1, :-1].sum() * cell),
        'cost_density': np.round(local, 10).tolist(),
        'longitudinal': np.round(field[1], 10).tolist(),
    }


def main(mode):
    side = 41 if mode == 'smoke' else 241
    rows = [density(power, 0.0625, side) for power in (1, 2)]
    for row in rows:
        assert row['gap_on_grid'] > 0 and row['excess_riemann'] > 0
    RESULTS.mkdir(parents=True, exist_ok=True)
    target = RESULTS / f'cost_map_{mode}.json'
    target.write_text(json.dumps({'mode': mode, 'rows': rows}), encoding='utf-8')
    for row in rows:
        print(mode, row['power'], row['gap_on_grid'], row['excess_riemann'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Momentum-resolved onsite-dimer excess for the square-lattice family.')
    parser.add_argument('mode', choices=('smoke', 'full'))
    main(parser.parse_args().mode)
