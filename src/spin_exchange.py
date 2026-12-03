import argparse
import hashlib
import itertools
import json
from pathlib import Path

import networkx as nx
import numpy as np

from chiral_resources import PAULI, tensor


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results' / 'energy'


def conflicts(first, second):
    cross = (first[0] & second[1]).bit_count() + (first[1] & second[0]).bit_count()
    return cross % 2 == 1


def bond_label(left, right, kind):
    support = (1 << left) | (1 << right)
    return (support if kind in (1, 2) else 0, support if kind in (2, 3) else 0)


def product(first, second):
    return first[0] ^ second[0], first[1] ^ second[1]


def honeycomb_algebra(side):
    def site(column, row, sublattice):
        return 2 * (side * (column % side) + row % side) + sublattice

    edges, faces = [], []
    for column, row in itertools.product(range(side), repeat=2):
        left = site(column, row, 0)
        edges.extend([(left, site(column-1, row, 1), 1), (left, site(column, row-1, 1), 2),
                      (left, site(column, row, 1), 3)])
        faces.append([left, site(column, row, 1), site(column+1, row, 0),
                      site(column+1, row-1, 1), site(column+1, row-1, 0), site(column, row-1, 1)])
    bonds = [bond_label(*edge) for edge in edges]
    lookup = {frozenset((left, right)): term for (left, right, _), term in zip(edges, bonds)}
    fluxes = []
    for face in faces:
        flux = (0, 0)
        for left, right in zip(face, face[1:] + face[:1]):
            flux = product(flux, lookup[frozenset((left, right))])
        fluxes.append(flux)
    corners = [product(first, second) for first, second in itertools.combinations(bonds, 2) if conflicts(first, second)]
    transverse = [bond_label(left, right, axis) for left, right, color in edges for axis in (1, 2, 3) if color != axis]
    assert len(set(bonds + corners + transverse)) == len(bonds + corners + transverse)
    assert all(not conflicts(term, flux) for term in bonds + corners for flux in fluxes)
    assert all(any(conflicts(term, flux) for flux in fluxes) for term in transverse)
    neighbor_counts = {key: sorted(set((sum(conflicts(term, other) for other in bonds),
                                         sum(conflicts(term, other) for other in corners)) for term in terms))
                       for key, terms in [('bonds', bonds), ('corners', corners)]}
    assert neighbor_counts == {'bonds': [(4, 12)], 'corners': [(6, 10)]}
    assert max(sum(conflicts(term, other) for other in transverse) for term in transverse) == 6
    star = [bond_label(0, color, axis) for color in (1, 2, 3) for axis in (1, 2, 3) if axis != color]
    size = max(len(subset) for length in range(7) for subset in itertools.combinations(star, length)
               if all(not conflicts(*pair) for pair in itertools.combinations(subset, 2)))
    assert size == 2
    stripe_signs = []
    if side % 2 == 0:
        for exchange_sign in (1, -1):
            signs = {site(column, row, sublattice): (-exchange_sign)**(column+row)
                     for column, row, sublattice in itertools.product(range(side), range(side), range(2))}
            values = [signs[left]*signs[right] for left, right, _ in edges]
            assert all(value == (1 if color == 3 else -exchange_sign) for value, (_, _, color) in zip(values, edges))
            stripe_signs.append(dict(exchange_sign=exchange_sign, aligned=sum(value for value, edge in zip(values, edges) if edge[2]==3),
                                     transverse=sum(value for value, edge in zip(values, edges) if edge[2]!=3)))
    return dict(torus_side=side, spins=2*side**2, transverse_bonds=len(transverse), fluxes=len(fluxes),
                every_transverse_term_flips_flux=True, largest_commuting_transverse_star=size,
                anticommuting_terms=neighbor_counts, transverse_degree=6, product_signs=stripe_signs)


def cluster_test(closed, exchange_values):
    size = 6 if closed else 4
    edges = [(index, (index+1) % size, 1+index % 3) for index in range(size if closed else size-1)]
    matrices, labels, classes = [], [], []
    for group in ('bond', 'transverse'):
        for left, right, color in edges:
            for axis in (1, 2, 3):
                if (axis == color) != (group == 'bond'):
                    continue
                matrices.append(tensor([PAULI[axis] if site in (left, right) else PAULI[0] for site in range(size)]))
                labels.append(bond_label(left, right, axis))
                classes.append(group)
    for first in range(len(edges) if closed else len(edges)-1):
        second = (first+1) % len(edges)
        matrices.append(1j * matrices[first] @ matrices[second])
        labels.append(product(labels[first], labels[second]))
        classes.append('corner')
    compatible = nx.Graph()
    compatible.add_nodes_from(range(len(labels)))
    compatible.add_edges_from((left, right) for left, right in itertools.combinations(range(len(labels)), 2)
                              if not conflicts(labels[left], labels[right]))
    cliques = list(nx.find_cliques(compatible))
    records = []
    for exchange in exchange_values:
        effective = 1-exchange
        chiral = .1
        weights = {'bond': -effective, 'transverse': exchange, 'corner': chiral}
        terms = [weights[group]*matrix for group, matrix in zip(classes, matrices)]
        ground = np.linalg.eigvalsh(sum(terms))[0]
        threshold = min(np.linalg.eigvalsh(sum(terms[index] for index in clique))[0] for clique in cliques)
        analytic = -effective * (size//2) - abs(exchange)*size
        assert ground <= threshold + 1e-11 and threshold >= analytic-1e-11
        records.append(dict(exchange=float(exchange), corner=chiral, energy=float(ground),
                            stabilizer_minimum=float(threshold), analytic_stabilizer_floor=analytic))
    return dict(spins=size, closed=closed, maximal_commuting_subsets=len(cliques), energies=records)


def main(mode):
    if mode == 'full':
        assert json.loads((RESULTS/'spin_exchange_smoke.json').read_text())['passed']
    data = json.loads((RESULTS/f'chiral_resources_{mode}.json').read_text())['zero_flux']
    interval_lower = data['interval_numerators'][0]/data['denominator']
    effective, exchange, chiral = .9, .1, .1
    excess = effective * interval_lower - exchange
    degree = 6*effective + 10*chiral + 6*exchange
    geometry = honeycomb_algebra(4 if mode == 'smoke' else 6)
    cluster = cluster_test(mode == 'full', [0., .1] if mode == 'smoke' else [-.1, 0., .1, .25])
    assert excess > (.15 if mode == 'full' else 0.)
    output = dict(mode=mode, passed=True, geometry=geometry, cluster=cluster,
                  couplings=dict(bond=1., corner=chiral, heisenberg=exchange),
                  size_independent_energy_floor=excess, gate_energy_coefficient=degree,
                  exact_stabilizer_energy_per_spin=-effective/2-exchange,
                  gates_per_spin_at_ground_energy_density=excess/degree,
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (RESULTS/f'spin_exchange_{mode}.json').write_text(json.dumps(output, indent=2), encoding='utf8')
    print(mode, 'verified', 'bulk floor', excess, 'gate density', excess/degree,
          'cluster stabilizer minima', [round(row['stabilizer_minimum'], 5) for row in cluster['energies']])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Check the stabilizer bound for the Kitaev-Heisenberg honeycomb model.')
    parser.add_argument('mode', choices=('smoke', 'full'))
    main(parser.parse_args().mode)
