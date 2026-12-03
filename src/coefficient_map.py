import argparse
import json
import math
from pathlib import Path

import numpy as np

from chern_constant import LOWER, UPPER, cone_row


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results' / 'energy'
DESIGN = ROOT / 'data' / 'energy' / 'coefficient_map_design.json'


def honeycomb_velocity(mesh):
    nodes = 2 * math.pi * np.arange(mesh) / mesh
    horizontal, vertical = np.meshgrid(nodes, nodes, indexing='ij')
    slopes = []
    for axis in range(2):
        if axis == 0:
            planar = 1j * np.exp(1j * horizontal)
            normal = (np.cos(horizontal) - np.cos(vertical - horizontal)) / 3
        else:
            planar = 1j * np.exp(1j * vertical)
            normal = (-np.cos(vertical) + np.cos(vertical - horizontal)) / 3
        slopes.append(float(np.sqrt(np.abs(planar)**2 + normal**2).max()))
    return slopes


def model_points(mesh):
    archive = json.loads((RESULTS / 'projector_bands_full.json').read_text(encoding='utf8'))
    rows = []
    for model in archive['models']:
        cost = sum(model['cost_interval']) / 2
        gap = model['gap_interval'][0]
        slopes = [1., 1.] if model['model'] == 'square' else honeycomb_velocity(mesh)
        rows.append(dict(model=model['model'], hopping_range=1, majorana_abs_chern=2, cost=cost, gap=gap,
                         velocity=slopes, normalized=cost * math.prod(slopes) / (2 * gap**3)))
    return rows


def run(mode):
    design = json.loads(DESIGN.read_text(encoding='utf8'))[mode]
    textures = [cone_row(radius, degree, mesh, design['radial_nodes'], include_origin, pairs)
                for radius, degree, mesh, include_origin, pairs in design['textures']]
    keys = ('radius', 'range_in_each_coordinate', 'target_abs_chern', 'gap_sampled', 'velocity_sampled',
            'normalized_sampled', 'normalized_analytic_lower', 'normalized_analytic_upper')
    textures = [{key: row[key] for key in keys} for row in textures]
    for row in textures:
        assert row['normalized_analytic_lower'] - 1e-9 <= row['normalized_sampled'] <= row['normalized_analytic_upper'] + 1e-9
    models = model_points(design['honeycomb_mesh'])
    assert all(row['normalized'] > UPPER for row in models)
    result = dict(mode=mode, passed=True, universal_lower=LOWER, small_gap_lower=1 / (4 * math.pi),
                  intracell_lower=1 / (2 * math.pi), upper_limit=UPPER, textures=textures, models=models)
    target = RESULTS / f'coefficient_map_{mode}.json'
    target.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf8')
    for row in textures:
        print(row['target_abs_chern'], row['radius'], row['range_in_each_coordinate'], round(row['normalized_sampled'], 6))
    for row in models:
        print(row['model'], round(row['normalized'], 6), row['velocity'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Collect normalized stabilizer costs for the coefficient figure.')
    parser.add_argument('mode', choices=('smoke', 'full'))
    run(parser.parse_args().mode)
