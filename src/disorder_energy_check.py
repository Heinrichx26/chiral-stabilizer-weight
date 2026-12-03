import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.linalg import polar
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results' / 'energy'
TOLERANCE = 2e-9


def disordered_kernel(side, seed):
    generator = np.random.default_rng(seed)
    coordinates = np.stack(np.unravel_index(np.arange(side * side), (side, side)), axis=1)
    kernel = np.zeros((4 * side * side, 4 * side * side))
    onsite = np.array([[0., 1.], [-1., 0.]])
    symmetric = (np.array([[0., 1.], [1., 0.]]), np.diag([1., -1.]))
    for column, position in enumerate(coordinates):
        indices = np.arange(4 * column, 4 * column + 2)
        kernel[np.ix_(indices, indices)] = (1 + generator.uniform(-.22, .22)) * onsite
        for axis, spin in enumerate(symmetric):
            neighbor = position.copy()
            neighbor[axis] = (neighbor[axis] + 1) % side
            first = 4 * np.ravel_multi_index(neighbor, (side, side))
            other = np.arange(first, first + 2)
            bond = -(spin + onsite) / 2
            kernel[np.ix_(indices, other)] = bond
            kernel[np.ix_(other, indices)] = -bond.T
            if axis == 0:
                weight = generator.choice([-1., 1.]) * generator.uniform(1.3, 1.7)
                kernel[indices[0] + 2, first + 3] = weight
                kernel[first + 3, indices[0] + 2] = -weight
    return kernel, np.repeat(coordinates, 4, axis=0)


def optimal_covariance(kernel):
    graph = nx.Graph()
    graph.add_nodes_from(range(len(kernel)))
    for first, second in zip(*np.nonzero(np.triu(kernel, 1))):
        graph.add_edge(int(first), int(second), weight=float(abs(kernel[first, second])))
    pairs = list(nx.max_weight_matching(graph))
    assigned = {vertex for pair in pairs for vertex in pair}
    remaining = sorted(set(graph) - assigned)
    pairs.extend(zip(remaining[::2], remaining[1::2], strict=True))
    covariance = np.zeros_like(kernel)
    for first, second in pairs:
        sign = 1. if kernel[first, second] == 0 else -np.sign(kernel[first, second])
        covariance[first, second] = sign
        covariance[second, first] = -sign
    return covariance


def bott_number(occupied, coordinates, side):
    unitaries = []
    for positions in coordinates.T:
        phases = np.exp(2j * np.pi * positions / side)
        compressed = occupied.conj().T @ (phases[:, None] * occupied)
        assert np.min(np.linalg.svdvals(compressed)) > .2
        unitaries.append(polar(compressed)[0])
    first, second = unitaries
    commutator = first @ second @ first.conj().T @ second.conj().T
    phases = np.angle(np.linalg.eigvals(commutator))
    assert np.max(np.abs(phases)) < np.pi - .1
    return float(np.sum(phases) / (2 * np.pi))


def rotated_reference(projector, covariance):
    maxima = np.abs(covariance).max(axis=1)
    strong = maxima > 1 / np.sqrt(2)
    frame = np.eye(len(strong), dtype=complex)
    reference = np.zeros_like(frame)
    for first, second in enumerate(np.abs(covariance).argmax(axis=1)):
        if not strong[first] or first >= second:
            continue
        sign = np.sign(covariance[first, second])
        frame[np.ix_([first, second], [first, second])] = np.array([[1., -1j * sign], [-1j * sign, 1.]]) / np.sqrt(2)
        reference[first, first] = 1
    difference = projector - frame @ reference @ frame.conj().T
    direct = np.sum(abs(difference) ** 2)
    rows = (np.sum(1 - maxima[strong]) + np.sum(~strong)) / 2
    assert strong.any() and (~strong).any()
    assert abs(direct - rows) < TOLERANCE
    assert direct <= np.sum(1 - maxima) / (2 * (1 - 1 / np.sqrt(2))) + TOLERANCE
    return dict(strong=int(sum(strong)), weak=int(sum(~strong)), row_sum_residual=float(abs(direct - rows)))


def check_open_boundary(side, seed):
    kernel, coordinates = disordered_kernel(side, seed)
    matrix = 1j * kernel
    spectrum, eigenvectors = np.linalg.eigh(matrix)
    occupied = eigenvectors[:, spectrum < 0]
    projector = occupied @ occupied.conj().T
    covariance = (2 * projector - np.eye(len(matrix))) / 1j
    assert abs(covariance.imag).max() < TOLERANCE
    covariance = covariance.real
    gap = float(np.min(abs(spectrum)))
    index = bott_number(occupied, coordinates, side)
    assert gap >= .78 - TOLERANCE and abs(abs(index) - 1) < TOLERANCE
    frame_check = rotated_reference(projector, covariance)
    inside = np.flatnonzero(np.all((coordinates > 0) & (coordinates < side - 1), axis=1))
    outside = np.setdiff1d(np.arange(len(matrix)), inside)
    interior = np.ix_(inside, inside)
    exterior = np.ix_(outside, outside)
    cross = np.ix_(inside, outside)
    boundary_weight = float(np.sum(np.linalg.svdvals(matrix[cross])))
    assert boundary_weight > 0
    dimer = optimal_covariance(kernel[interior])
    optimal = (np.eye(len(inside)) + 1j * dimer) / 2
    comparison = np.zeros_like(projector)
    comparison[interior] = optimal
    comparison[exterior] = projector[exterior]
    difference = comparison - projector
    distance = float(np.sum(abs(difference) ** 2))
    excitation = float(np.trace(matrix @ difference).real)
    row_loss = float(np.sum(1 - np.max(abs(covariance[inside]), axis=1)))
    stabilizer = float(np.trace(matrix[interior] @ optimal).real / 2)
    open_ground = -float(np.abs(np.linalg.eigvalsh(matrix[interior])).sum()) / 4
    bulk_trial = float(np.trace(matrix[interior] @ projector[interior]).real / 2)
    exchange = float(np.vdot(matrix[cross], projector[cross]).real)
    residual = abs(2 * (stabilizer - bulk_trial) - excitation - 2 * exchange)
    assert residual < TOLERANCE
    assert excitation + TOLERANCE >= gap * distance
    assert distance + TOLERANCE >= row_loss / 2
    assert bulk_trial + TOLERANCE >= open_ground
    assert abs(exchange) < boundary_weight + TOLERANCE
    assert stabilizer - open_ground + TOLERANCE >= gap * row_loss / 4 - boundary_weight
    return dict(side=side, open_side=side - 2, seed=seed, gap=gap, torus_bott=index,
                reference=frame_check, excitation=excitation, distance_squared=distance,
                row_loss=row_loss, boundary_trace_norm=boundary_weight, cross_term=exchange,
                bookkeeping_residual=residual, open_excess=stabilizer - open_ground,
                open_gap=float(np.min(abs(np.linalg.eigvalsh(matrix[interior])))))


def run(mode):
    if mode == 'full':
        assert json.loads((OUTPUT / 'disorder_bound_smoke.json').read_text(encoding='utf-8'))['passed']
    layout = [(5, 4172)] if mode == 'smoke' else [(side, 5340 + trial) for side in (6, 7, 8) for trial in range(4)]
    with threadpool_limits(limits=1):
        records = [check_open_boundary(side, seed) for side, seed in layout]
    payload = dict(mode=mode, passed=True, finite_torus_checks=records,
                   max_trace_residual=max(row['bookkeeping_residual'] for row in records))
    file = OUTPUT / f'disorder_bound_{mode}.json'
    temporary = file.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    temporary.replace(file)
    print(mode, 'cases', len(records), 'maximum trace residual', payload['max_trace_residual'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Check real-space dimer and open-boundary inequalities.')
    parser.add_argument('mode', choices=('smoke', 'full'))
    run(parser.parse_args().mode)
