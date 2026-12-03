import json
import math
from pathlib import Path

import numpy as np

from fixed_range_optimum import Model

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results' / 'energy'
STAGES = ('full', 'seeded', 'refined', 'range3_full')


def main():
    candidates = {}
    for stage in STAGES:
        data = json.loads((RESULTS / f'fixed_range_optimum_{stage}.json').read_text(encoding='utf8'))
        checks = json.loads((RESULTS / f'fixed_range_verify_{stage}_full.json').read_text(encoding='utf8'))
        for entry in data['ranges']:
            best = entry['best'][0]
            cert = [row['certified'] for row in checks if row.get('range') == entry['range'] and 'certified' in row]
            torus = [row for row in checks if row.get('range') == entry['range'] and 'finite_cost' in row]
            model = Model(entry['range'])
            c0, cy, sx, sz = model.split(np.asarray(best['parameters']))
            cross = (np.abs(cy) + np.abs(sx)) / 2
            record = {'stage': stage, 'range': entry['range'], 'coefficient': best['coefficient'],
                      'certified_upper': cert[0]['coefficient_upper'] if cert else None,
                      'gap': best['gap'], 'velocity': [best['vx'], best['vy']], 'cost': best['cost'],
                      'chern': round(best['chern']), 'dominant_bond': model.half[int(np.argmax(cross))].tolist(),
                      'intracell_weight': float(abs(c0)), 'dominant_weight': model.bond_weight(best['parameters']),
                      'torus_costs': {row['side']: row['finite_cost'] for row in torus},
                      'parameters': best['parameters'], 'qwz_coefficient': entry['qwz']['coefficient']}
            if entry['range'] not in candidates or record['certified_upper'] < candidates[entry['range']]['certified_upper']:
                candidates[entry['range']] = record
    rows = [candidates[r] for r in sorted(candidates)]
    running = math.inf
    for row in rows:
        running = min(running, row['certified_upper'])
        row['best_certified_up_to_range'] = running
        print(row['range'], row['stage'], round(row['coefficient'], 5), round(row['certified_upper'], 5),
              row['dominant_bond'], round(running, 5))
    (RESULTS / 'fixed_range_summary_full.json').write_text(json.dumps({'rows': rows, 'universal_lower':
                                                                       1 / (2 * math.pi * ((1 + 5 ** .5) / 2) ** 2)},
                                                                      indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
