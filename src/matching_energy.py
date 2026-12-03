import argparse
import itertools
import json
import math
from pathlib import Path

import networkx as nx
import numpy as np
from mpmath import iv
from scipy.optimize import brentq


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'energy'


def optimal_matching(kernel):
    graph = nx.Graph()
    graph.add_nodes_from(range(len(kernel)))
    for first, second in zip(*np.nonzero(np.triu(kernel, 1))):
        graph.add_edge(int(first), int(second), weight=float(abs(kernel[first, second])))
    matching = nx.max_weight_matching(graph)
    return -0.5 * sum(abs(kernel[first, second]) for first, second in matching)


def symplectic(first, second, modes):
    mask = (1 << modes) - 1
    return (((first & mask) & (second >> modes)).bit_count()
            + ((first >> modes) & (second & mask)).bit_count()) % 2


def product(first, second, modes):
    mask = (1 << modes) - 1
    first_x, first_z = first & mask, first >> modes
    second_x, second_z = second & mask, second >> modes
    exponent = ((first_x & first_z).bit_count() + (second_x & second_z).bit_count()
                + 2 * (first_z & second_x).bit_count()
                - ((first_x ^ second_x) & (first_z ^ second_z)).bit_count())
    return 1j ** (exponent % 4)


def stabilizer_vertices(modes, terms=None):
    groups = {(0,): ()}
    for _ in range(modes):
        extensions = {}
        for basis, generators in groups.items():
            for element in range(1, 4**modes):
                if element in basis or any(symplectic(element, prior, modes) for prior in generators):
                    continue
                span = tuple(sorted((*basis, *(element ^ prior for prior in basis))))
                if span not in extensions:
                    extensions[span] = (*generators, element)
        groups = extensions
    if terms is None:
        majoranas = []
        for site in range(modes):
            prefix = (1 << site) - 1
            majoranas.extend(((1 << site) | (prefix << modes),
                               (1 << site) | ((prefix | (1 << site)) << modes)))
        terms = [(first ^ second, (1j * product(first, second, modes)).real)
                 for first, second in itertools.combinations(majoranas, 2)]
    rows = []
    for generators in groups.values():
        for assignment in itertools.product((-1, 1), repeat=modes):
            expectations = {0: 1}
            for generator, sign in zip(generators, assignment):
                expectations.update({prior ^ generator: value * sign * product(prior, generator, modes).real
                                     for prior, value in expectations.items()})
            rows.append([sign * expectations.get(term, 0) for term, sign in terms])
    result = np.array(rows)
    expected = 2**modes * math.prod(2**count + 1 for count in range(1, modes + 1))
    assert len(rows) == expected
    return result


def check_arbitrary_hamiltonians(modes, total):
    generator = np.random.default_rng(660171 + modes)
    vertices = stabilizer_vertices(modes)
    upper = np.triu_indices(2*modes, 1)
    errors = []
    for trial in range(total):
        weights = generator.normal(size=len(upper[0]))
        if trial % 2:
            weights[generator.uniform(size=len(weights)) < .45] = 0
        kernel = np.zeros((2*modes, 2*modes))
        kernel[upper] = weights
        kernel -= kernel.T.copy()
        enumerated = float(np.min(vertices @ weights)) / 2
        errors.append(abs(enumerated - optimal_matching(kernel)))
    assert max(errors) < 1e-12
    return dict(modes=modes, stabilizer_states=len(vertices), trials=total, max_residual=max(errors))


def lattice(length):
    zero = 2 * length * length
    kernel = np.zeros((zero, zero))
    local = np.array([[0., 1.], [-1., 0.]])
    horizontal = np.array([[0., 0.], [1., 0.]])
    vertical = np.array([[.5, -.5], [.5, -.5]])
    for row, column in itertools.product(range(length), repeat=2):
        site = 2 * (row*length+column)
        start = slice(site, site+2)
        kernel[start,start] += local
        for delta_row, delta_column, block in ((1, 0, horizontal), (0, 1, vertical)):
            destination = 2*(((row+delta_row) % length)*length + (column+delta_column) % length)
            end = slice(destination, destination+2)
            kernel[start,end] += block
            kernel[end,start] -= block.T
    return kernel


def dispersion(mesh):
    direction = 1 - np.cos(2*np.pi*np.arange(mesh)/mesh)
    return np.sqrt(1 + 2 * direction[:, None] * direction[None, :])


def lattice_check(length):
    kernel = lattice(length)
    dimension = length**2
    matched = optimal_matching(kernel)/dimension
    assert np.max(np.abs(kernel)) <= 1 and abs(matched+.5) < 1e-12
    positive = np.linalg.eigvalsh(1j*kernel)[dimension:]
    exact = dispersion(length)
    error = float(np.max(np.abs(np.sort(exact.ravel())-positive)))
    assert error < 1e-11
    return dict(side=length, matching_energy_per_cell=matched, bogoliubov_max_residual=error,
                ground_energy_per_cell=float(-.5*positive.mean()))


def thermal_interval(mesh, beta):
    iv.dps = 35
    cosines = [iv.cos(2*iv.pi*index/mesh) for index in range(mesh)]
    intervals = [iv.sqrt(1+2*(1-first)*(1-second)) for first in cosines for second in cosines]
    mean = sum(energy*(1-iv.exp(-beta*energy))/(1+iv.exp(-beta*energy)) for energy in intervals)/mesh**2
    error = 2 * iv.pi / mesh
    enclosure = (mean-error).a, (mean+error).b
    lower, upper = (float(endpoint) for endpoint in enclosure)
    return dict(beta=beta, mesh=mesh, mean_quadrature=str(mean), lower_bound=str(enclosure[0]),
                upper_bound=str(enclosure[1]), below_stabilizer_energy=lower>1,
                above_stabilizer_energy=upper<1)


def main(mode):
    small = mode=='smoke'
    check = check_arbitrary_hamiltonians(2 if small else 3, 8 if small else 128)
    lattices = [lattice_check(side) for side in ((3, 4) if small else (3, 4, 5, 6, 8))]
    energies = dispersion(32 if small else 256)
    ground = -.5*float(energies.mean())
    crossing = brentq(lambda beta: float(np.mean(energies*np.tanh(beta*energies/2)))-1, .05, 3.)
    intervals = ([thermal_interval(32, 2.)] if small else
                 [thermal_interval(96, beta) for beta in (.60, .70, .80, .90, 1., 2.)])
    assert intervals[-1]['below_stabilizer_energy']
    record = dict(mode=mode, projected_stabilizers=check, lattices=lattices, bulk_ground_estimate=ground,
                  bulk_stabilizer_energy=-.5, beta_crossing_estimate=crossing,
                  temperature_crossing_estimate=1/crossing, interval_checks=intervals)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/(mode+'.json')).write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(check, 'ground', ground, 'crossing beta, kBT', crossing, 1/crossing)
    for row in intervals:
        print(row['beta'],row['lower_bound'][:20],row['upper_bound'][:20],row['below_stabilizer_energy'])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke','full'))
    main(parser.parse_args().mode)
