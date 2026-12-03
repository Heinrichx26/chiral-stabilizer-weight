import argparse
import hashlib
import json
from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import isqrt
from pathlib import Path

import numpy as np

from spin_exchange import bond_label, conflicts, product


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results' / 'energy'


def multiply(first, second):
    coefficients = Counter()
    for (first_x, first_y), left in first.items():
        for (second_x, second_y), right in second.items():
            coefficients[first_x + second_x, first_y + second_y] += left * right
    return coefficients


def moments():
    sine = {}
    for horizontal, vertical, sign in ((1, 0, 1), (0, 1, -1), (-1, 1, 1)):
        sine[horizontal, vertical] = Fraction(sign, 2)
        sine[-horizontal, -vertical] = Fraction(-sign, 2)
    weight = {index: -value for index, value in multiply(sine, sine).items()}
    hopping = {(0, 0): 1, (1, 0): 1, (0, 1): 1}
    adjoint = {(-horizontal, -vertical): value for (horizontal, vertical), value in hopping.items()}
    squared_hopping = multiply(hopping, adjoint)
    averages = (weight[0, 0], multiply(weight, squared_hopping)[0, 0], multiply(weight, weight)[0, 0])
    assert averages == (Fraction(3, 2), Fraction(3, 2), Fraction(45, 8))
    return averages


def sqrt_floor(value, denominator=10**12):
    scaled = value * denominator**2
    numerator = isqrt(scaled.numerator // scaled.denominator)
    lower = Fraction(numerator, denominator)
    assert lower**2 <= value < (lower + Fraction(1, denominator))**2
    return lower


def local_spin_checks():
    axes = (1, 2, 3)
    triples = [[bond_label(0, edge, axes[(index + offset) % 3]) for index, edge in enumerate(axes)]
               for offset in (1, 2)]
    assert len(set(triples[0] + triples[1])) == 6
    assert all(conflicts(left, right) for triple in triples for left, right in combinations(triple, 2))
    ring_colors = (3, 1, 2, 3, 1, 2)
    ring = [bond_label(site, (site + 1) % 6, color) for site, color in enumerate(ring_colors)]
    monomials = {(0, 0)}
    for term in ring:
        monomials |= {product(label, term) for label in monomials}
    transverse = {bond_label(site, (site + 1) % 6, axis) for site, color in enumerate(ring_colors)
                  for axis in axes if axis != color}
    assert len(transverse) == 12 and monomials.isdisjoint(transverse)
    spans = []
    for direction in (-1, 1):
        neighbors = ((direction, 0), (0, direction), (0, 0))
        for first, second in combinations(neighbors, 2):
            spans.append(sum(max(coords) - min(coords) for coords in zip((0, 0), first, second)))
    assert sorted(spans) == [1, 1, 1, 1, 2, 2]
    return dict(anticommuting_transverse_triples=len(triples), ring_transverse_terms=len(transverse),
                corner_spans=spans)


def mass_bound(exchange, corner, zero_field, mesh):
    effective = 1 - exchange
    increment = (sqrt_floor(effective**2 + 15 * corner**2) - effective) / 5
    floor = effective * zero_field - abs(exchange) + increment
    exchange_width = (sqrt_floor(Fraction(3)) + Fraction(1, 10**12)) * abs(exchange)
    same_exchange_gain = max(Fraction(0), increment - exchange_width)
    weight = max(4 * effective + 12 * abs(corner), 6 * effective + 10 * abs(corner)) + 6 * abs(exchange)
    angles = 2 * np.pi * (np.arange(mesh) + .5) / mesh
    horizontal, vertical = angles[:, None], angles[None, :]
    hopping = float(effective) * np.abs(1 + np.exp(1j * horizontal) + np.exp(1j * vertical))
    sine = np.sin(horizontal) - np.sin(vertical) + np.sin(vertical - horizontal)
    observed = float(np.mean(np.hypot(hopping, 2 * float(corner) * sine) - hopping) / 2)
    assert observed >= float(increment) - 1e-12
    return dict(exchange=str(exchange), corner=str(corner), increment_floor=str(increment),
                true_cost_increase_floor=str(same_exchange_gain),
                energy_floor_per_spin=str(floor), gate_density_floor=str(floor / weight),
                anticommutation_weight=str(weight), midpoint_check=observed)


def face_sites(column, row):
    return ((column, row, 0), (column, row, 1), (column + 1, row, 0),
            (column + 1, row - 1, 1), (column + 1, row - 1, 0), (column, row - 1, 1))


def open_square(side, exchange, corner):
    effective = 1 - exchange
    anchors = [(column, row) for column in range(side - 1) for row in range(1, side)]
    classes = [[position for position in anchors if (position[0] - position[1]) % 3 == color]
               for color in range(3)]
    packing = max(classes, key=len)
    occupied = [site for position in packing for site in face_sites(*position)]
    assert len(set(occupied)) == len(occupied) == 6 * len(packing)
    assert all(0 <= column < side and 0 <= row < side for column, row, _ in occupied)
    assert len(packing) >= ((side - 1)**2 + 2) // 3
    cells = side**2
    stabilizer_floor = -(effective + 2 * abs(exchange)) * cells
    trial_energy = -4 * effective * len(packing)
    block_floor = (stabilizer_floor - trial_energy) / cells
    boundary = 2 * effective + 4 * abs(exchange) + 8 * abs(corner)
    transfer = 2 * boundary / side
    return dict(side=side, exchange=str(exchange), corner=str(corner), faces=len(packing),
                stabilizer_total_floor=str(stabilizer_floor), trial_total=str(trial_energy),
                block_floor_per_cell=str(block_floor), boundary_penalty_per_cell=str(transfer),
                bulk_floor_per_cell=str(block_floor - transfer))


def main(mode):
    if mode == 'full':
        assert json.loads((RESULTS / 'honeycomb_gap_smoke.json').read_text())['passed']
    base = json.loads((RESULTS / f'chiral_resources_{mode}.json').read_text())
    assert base['hexagon']['hexagon_charpoly_verified']
    base_interval = base['zero_flux']
    zero_field = Fraction(base_interval['interval_numerators'][0], base_interval['denominator'])
    mesh = 64 if mode == 'smoke' else 512
    tenth = Fraction(1, 10)
    mass = [mass_bound(exchange, corner, zero_field, mesh)
            for exchange in (Fraction(0), tenth) for corner in (Fraction(0), tenth)]
    small_exchange = mass_bound(Fraction(1, 200), tenth, zero_field, mesh)
    assert Fraction(small_exchange['true_cost_increase_floor']) > Fraction(58, 10000)
    sides = (36, 96) if mode == 'smoke' else (36, 64, 96, 128)
    boxes = [open_square(side, exchange, tenth) for side in sides for exchange in (Fraction(0), tenth)]
    assert Fraction(boxes[0]['bulk_floor_per_cell']) > 0 and Fraction(boxes[-1]['bulk_floor_per_cell']) > 0
    step_count = 10 if mode == 'smoke' else 100
    profiles = []
    for exchange in (Fraction(0), tenth):
        effective = 1 - exchange
        for step in range(step_count + 1):
            corner = Fraction(step, 4 * step_count)
            increment = (sqrt_floor(effective**2 + 15 * corner**2) - effective) / 5
            profiles.append(dict(exchange=str(exchange), corner=str(corner),
                                 floor=str(effective * zero_field - abs(exchange) + increment)))
    report = dict(mode=mode, passed=True, moments=[str(value) for value in moments()], profiles=profiles,
                  local_spin_checks=local_spin_checks(), nonzero_exchange_comparison=small_exchange,
                  base_floor=str(zero_field), mesh_for_crosscheck=mesh, mass=mass, squares=boxes,
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (RESULTS / f'honeycomb_gap_{mode}.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
    for row in (mass[1], mass[3]):
        print(mode, row['exchange'], 'energy and gate density per spin',
              float(Fraction(row['energy_floor_per_spin'])), float(Fraction(row['gate_density_floor'])))
    for row in (boxes[0], boxes[-1]):
        print('square', row['side'], row['block_floor_per_cell'], row['boundary_penalty_per_cell'], row['bulk_floor_per_cell'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Certify open-square and chiral-mass energy bounds on the honeycomb lattice.')
    parser.add_argument('mode', choices=('smoke', 'full'))
    main(parser.parse_args().mode)
