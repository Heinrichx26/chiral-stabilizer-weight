import argparse
import hashlib
import json
from pathlib import Path

import fitz
import networkx as nx
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'experimental'
RESULTS = ROOT / 'results' / 'energy'
FACES = [[5, 6, 8, 3, 9, 4], [9, 3, 0, 1, 12, 10], [8, 7, 13, 2, 0, 3],
         [12, 1, 19, 20, 21, 11], [0, 2, 17, 18, 19, 1], [13, 14, 15, 16, 17, 2]]
SITES = [(0, 0), (-1, -1), (1, -1), (0, 2), (-1, 5), (0, 6), (1, 5), (2, 2),
         (1, 3), (-1, 3), (-2, 2), (-3, -1), (-2, 0), (2, 0), (3, -1), (3, -3),
         (2, -4), (1, -3), (0, -4), (-1, -3), (-2, -4), (-3, -3)]


def extract():
    file = DATA / 'trapped_ion' / 'publication.pdf'
    expected = '2078557979179327ee2f3d3a347197fb7baf158cad188549c821704e1bf36470'
    assert hashlib.sha256(file.read_bytes()).hexdigest() == expected
    with fitz.open(file) as document:
        draws = {item['seqno']: item for item in document[4].get_drawings()}
        zero = draws[830]['rect'].y0
        scale = 17.5 / (zero - draws[868]['rect'].y0)
        raw = [scale * (zero - draws[index]['rect'].y0) for index in (815, 816, 817)]
        errors = [scale * (draws[low]['rect'].y0 - draws[high]['rect'].y0) / 2
                  for low, high in ((886, 887), (889, 890), (892, 893))]
        ticks = sorted({round(item['rect'].y0, 2) for item in draws.values()
                        if abs(item['rect'].x0 - draws[830]['rect'].x0) < .02 and
                        abs(item['rect'].width - draws[830]['rect'].width) < .02 and
                        item['rect'].height == 0 and draws[868]['rect'].y0-.01 <= item['rect'].y0 <= zero+.01})
        assert len(ticks) == 8 and np.allclose(np.diff(ticks) * scale, 2.5, atol=.004)
        assert max(abs(value - round(value*150)/150) for value in raw) < .0002
        assert '300 shots were used for each of the energy' in ' '.join(page.get_text().replace('\n', ' ') for page in document)
    graph = nx.Graph()
    for face in FACES:
        nx.add_cycle(graph, face)
    matching = nx.max_weight_matching(graph, maxcardinality=True)
    partitions = sorted(map(len, nx.bipartite.sets(graph)))
    assert len(matching) == partitions[0] == 10 and graph.number_of_edges() == 27
    directions = {(1, 1): 'XX', (1, -1): 'YY', (0, 2): 'ZZ'}
    color_edges = {name: [] for name in directions.values()}
    for left, right in sorted(tuple(sorted(edge)) for edge in graph.edges):
        displacement = tuple(np.subtract(SITES[left], SITES[right]))
        direction = max(displacement, tuple(-coord for coord in displacement))
        color_edges[directions[direction]].append((left, right))
    assert all(len(edges) == 9 and nx.is_matching(graph, edges) for edges in color_edges.values())
    anti_degree = max(graph.degree[left] + graph.degree[right] - 2 for left, right in graph.edges)
    assert anti_degree == 4
    shots = 300
    family_alpha = .05
    digitization_margin = .01
    grouping_square_sum = sum(len(edges)**2 for edges in color_edges.values())
    allocation_free_sum = len(matching) * graph.number_of_edges()
    statistical_margin = float(np.sqrt(2 * grouping_square_sum * np.log(8 / family_alpha) / shots))
    allocation_free_margin = float(np.sqrt(2 * allocation_free_sum * np.log(8 / family_alpha) / shots))
    observed = float(sum(raw))
    lower = observed - digitization_margin - statistical_margin
    allocation_free_lower = observed - digitization_margin - allocation_free_margin
    record = dict(source_arxiv='2507.08939v3', doi='10.1103/wj7x-kwdg', source_sha256=expected,
                  figure='2(b), Raw XX, YY, ZZ', page=5, spins=22, edges=27, faces=FACES,
                  edges_sorted=sorted([sorted(edge) for edge in graph.edges]),
                  maximum_matching=sorted([sorted(edge) for edge in matching]), bipartition_sizes=partitions,
                  threshold=10, raw_components=raw, reported_standard_errors=errors, observed_sum=observed,
                  anticommutation_weight=anti_degree, shots_per_observable=shots, color_edges=color_edges,
                  grouping_square_sum=grouping_square_sum, signed_linear_witnesses=8,
                  allocation_free_square_sum_upper=allocation_free_sum,
                  allocation_free_lower=allocation_free_lower,
                  allocation_free_gates_lower=max(0., (allocation_free_lower-10)/anti_degree),
                  confidence=1-family_alpha, statistical_margin=statistical_margin,
                  digitization_margin=digitization_margin, energy_sum_lower=lower,
                  gates_point=(observed-10)/anti_degree, gates_lower=max(0., (lower-10)/anti_degree),
                  uniform_energy_bias_allowance=(lower-10)/27,
                  assumptions=['Independent repetitions and independently acquired compatible-setting batches.',
                               'Trusted Pauli measurement; systematic readout bias is not included in the shot bound.',
                               'Color-batch limit: 300 observations of each of three nine-bond settings; arbitrary within-shot correlations.',
                               'Allocation-free limit: 300 uses per bond, independent shots of arbitrary compatible subsets.',
                               'Each displayed magnitude is the absolute value of the corresponding color energy sum.',
                               'All eight signs of the three color totals are covered simultaneously.'])
    assert 13.35 < observed < 13.37 and record['gates_lower'] > .12 and record['allocation_free_gates_lower'] > .08
    return record


def main(mode):
    if mode == 'full':
        assert json.loads((RESULTS / 'experimental_magic_smoke.json').read_text())['passed']
    ion = extract()
    source = DATA / 'trapped_ion' / 'extracted_bond_data.json'
    source.write_text(json.dumps(ion, indent=2), encoding='utf8')
    reference = DATA / 'park_moon' / 'publication.pdf'
    assert hashlib.sha256(reference.read_bytes()).hexdigest() == '9730b7779e1422936918862dedc8c8b9d1fd4c6031cf4510da659bb94108e3c8'
    with fitz.open(reference) as document:
        text = ' '.join(page.get_text() for page in document)
        assert all(entry in text for entry in ('6.1083', '0.1613', '3.0180', '0.2769'))
    checks = [dict(platform='IBM Heron', spins=8, measured_energy=-6.1083, reported_uncertainty=.1613,
                   threshold=-4., excess_per_spin=2.1083/8, uncertainty_per_spin=.1613/8,
                   source_arxiv='2506.09156v2', doi='10.1103/ybft-6cb4'),
              dict(platform='IBM Heron', spins=12, measured_energy=-3.0180, reported_uncertainty=.2769,
                   threshold=-6., excess_per_spin=-2.9820/12, uncertainty_per_spin=.2769/12,
                   source_arxiv='2506.09156v2', doi='10.1103/ybft-6cb4')]
    record = dict(mode=mode, passed=True, ion=ion, superconducting=checks,
                  extracted_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    (RESULTS / f'experimental_magic_{mode}.json').write_text(json.dumps(record, indent=2), encoding='utf8')
    print(mode, 'verified', 'observed', round(ion['observed_sum'], 6),
          '95% lower', round(ion['energy_sum_lower'], 6), 'gate lower', round(ion['gates_lower'], 6))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Extract published quantum-processor bond energies and bound a logical gate count.')
    parser.add_argument('mode', choices=('smoke', 'full'))
    main(parser.parse_args().mode)
