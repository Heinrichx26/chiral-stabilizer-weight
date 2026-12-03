import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.special import expit, logsumexp
from scipy.sparse import coo_matrix
from threadpoolctl import threadpool_limits

from hubbard_cluster import hopping, thermal


OUTPUT = Path(__file__).resolve().parents[1] / 'results' / 'energy'
BETA = 5.


def hops(states, target, source):
    source_bit, target_bit = 1 << source, 1 << target
    allowed = (states & source_bit != 0) & (states & target_bit == 0)
    indices = np.flatnonzero(allowed)
    between = ((1 << max(target, source)) - 1) ^ ((1 << (min(target, source) + 1)) - 1)
    parity = np.bitwise_count((states[indices] & between).astype(np.uint32)).astype(np.int32) % 2
    signs = 1 - 2 * parity
    return indices, states[indices] ^ (source_bit | target_bit), signs


def blocks(shape):
    cells = math.prod(shape)
    momenta = np.array(list(np.ndindex(shape)))
    states = np.arange(1 << (2 * cells), dtype=np.int32)
    occupations = ((states[:, None] >> np.arange(2 * cells)) & 1).astype(np.int8)
    populations = occupations.sum(axis=1)
    total = (occupations[:, ::2] + occupations[:, 1::2]) @ momenta % shape
    labels = (populations * shape[0] + total[:, 0]) * shape[1] + total[:, 1]
    groups = np.split(np.argsort(labels, kind='stable'), np.cumsum(np.unique(labels, return_counts=True)[1])[:-1])
    sums = (momenta[:, None, :] + momenta[None, :, :]) % shape
    dest = np.ravel_multi_index(sums.transpose(2, 0, 1), shape)
    minus = np.ravel_multi_index((-momenta % shape).T, shape)
    for group in groups:
        basis = states[group]
        filled = int(populations[group[0]])
        local_occ = occupations[group]
        first_charge = local_occ[:, ::2].sum(axis=1)
        diagonal = first_charge * (filled-first_charge)/cells - filled/2 + cells/4
        matrix_rows, matrix_cols, coefficients = [], [], []
        for transfer in range(1, cells):
            for second in range(cells):
                initial, intermediate, right_sign = hops(basis, 2*dest[second, minus[transfer]]+1, 2*second+1)
                for first in range(cells):
                    allowed, final, left_sign = hops(intermediate, 2*dest[first, transfer], 2*first)
                    if len(allowed):
                        rows = np.searchsorted(basis, final)
                        assert np.array_equal(basis[rows], final)
                        matrix_rows.append(rows)
                        matrix_cols.append(initial[allowed])
                        coefficients.append(left_sign * right_sign[allowed] / cells)
        matrix_rows.append(np.arange(len(group))); matrix_cols.append(matrix_rows[-1]); coefficients.append(diagonal)
        interaction = coo_matrix((np.concatenate(coefficients), (np.concatenate(matrix_rows), np.concatenate(matrix_cols))),
                                 shape=(len(group), len(group))).tocsr()
        assert np.max(abs((interaction-interaction.T).data), initial=0.) < 1e-13
        flips = []
        for index in range(cells):
            columns, final, signs = hops(basis, 2*index, 2*index+1)
            flips.append((np.searchsorted(basis, final), columns, signs))
        yield filled, local_occ, interaction, flips


def band(shape, phases):
    momenta = (2*np.pi*np.array(list(np.ndindex(shape))) + phases) / shape
    first, second = momenta.T
    return np.stack((np.sin(first), np.sin(second), np.cos(first)+np.cos(second)-1), axis=1)


def kinetic(local_occ, flips, bloch):
    asymmetry = local_occ[:, ::2] - local_occ[:, 1::2]
    matrix = np.diag(asymmetry @ bloch[:, 2]).astype(complex, order='F')
    for (rows, columns, signs), vector in zip(flips, bloch):
        matrix[rows, columns] = signs * (vector[0] - 1j*vector[1])
        matrix[columns, rows] = matrix[rows, columns].conj()
    return matrix


def free_reference(bloch, coupling):
    energies = np.linalg.norm(bloch, axis=1)
    cells = len(energies)
    single = np.r_[-energies, energies]
    measured = float(single @ expit(-BETA*single) / cells)
    local = np.mean(bloch * (np.tanh(BETA*energies/2)/energies)[:, None], axis=0)
    width = (abs(coupling) - coupling*(local@local)) / 4
    starts = np.arange(100)/100
    def pressure(beta):
        return np.logaddexp(0, -beta*single).sum() / cells
    upper = min((pressure(BETA*start) - pressure(BETA))/(BETA*(1-start)) + width/(1-start) for start in starts)
    return measured, float(upper if coupling else measured)


def run_shape(args):
    shape, coupling, twist_list, threads = args
    cells = math.prod(shape)
    bands = [band(shape, np.pi*np.array(twist)) for twist in twist_list]
    sectors = [[] for _ in twist_list]
    maxima = []
    levels_total = 0
    with threadpool_limits(limits=threads):
        for filled, local_occ, interaction, flips in blocks(shape):
            dimension = len(local_occ)
            maxima.append(dimension)
            levels_total += dimension
            for index, bloch in enumerate(bands):
                bare = kinetic(local_occ, flips, bloch)
                hermitian = bare + coupling*interaction.toarray()
                levels, frame = eigh(hermitian, driver='evd', overwrite_a=True, check_finite=False)
                log_weights = -BETA*levels
                log_partition = logsumexp(log_weights)
                weights = np.exp(log_weights-log_partition)
                interaction_mean = np.sum(frame.conj() * (interaction @ frame), axis=0).real
                energy = (levels - coupling*interaction_mean) @ weights / cells
                sectors[index].append((float(log_partition), float(energy), filled/cells))
    assert levels_total == 4**cells
    output = []
    for twist, bloch, traces in zip(twist_list, bands, sectors):
        log_partitions, energies, charges = np.array(traces).T
        weights = np.exp(log_partitions-logsumexp(log_partitions))
        mean_energy = float(weights @ energies)
        filling = float(weights @ charges)
        free, upper = free_reference(bloch, coupling)
        one_particle = np.linalg.eigvalsh(hopping(shape, list(np.pi*np.array(twist))))
        assert abs(free-one_particle@expit(-BETA*one_particle)/cells) < 1e-12
        assert abs(filling-1) < 2e-11 and mean_energy <= upper + 2e-11
        if coupling == 0:
            assert abs(mean_energy - free) < 2e-11
        output.append(dict(shape=list(shape), coupling=coupling, twists_pi=twist, beta=BETA, energy=mean_energy,
                           free=free, upper=upper, filling=filling, fock_dimension=levels_total,
                           max_block=max(maxima), sectors=len(maxima)))
    return output


def main(mode):
    twists = [[0, 0], [1, 0], [0, 1], [1, 1]]
    if mode == 'smoke':
        jobs = [((2, 2), coupling, twists, 1) for coupling in (0., 2.)]
        jobs.append(((3, 2), 0., [[1, 1]], 1))
        jobs.append(((3, 2), 2., [[0, 1]], 1))
        rows = [row for job in jobs for row in run_shape(job)]
        for row in rows:
            if row['shape'] == [2, 2] or row['coupling'] == 2.:
                with threadpool_limits(limits=2):
                    expected = thermal(tuple(row['shape']), list(np.pi*np.array(row['twists_pi'])), row['coupling'], BETA)
                assert abs(expected['energy'] - row['energy']) < 2e-12
                row['real_space_residual'] = float(abs(expected['energy'] - row['energy']))
    else:
        assert json.loads((OUTPUT/'hubbard_sizes_smoke.json').read_text())['passed']
        jobs = [(shape, coupling, twists, 1 if shape != (4, 2) else 2)
                for shape, coupling in product(((2, 2), (3, 2), (4, 2)), (-1., 0., 1., 2.))]
        with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
            rows = [row for batch in pool.map(run_shape, jobs) for row in batch]
    means = []
    for shape, coupling in sorted({(tuple(row['shape']), row['coupling']) for row in rows}):
        subset = [row for row in rows if tuple(row['shape'])==shape and row['coupling']==coupling]
        values = [row['energy'] for row in subset]
        means.append(dict(shape=shape, coupling=coupling, mean=float(np.mean(values)), interval=[min(values),max(values)],
                          mean_upper=float(np.mean([row['upper'] for row in subset])), twists=len(subset)))
    output = dict(passed=True, mode=mode, beta=BETA, chemical_potential=0., thermal=rows, twist_means=means)
    target = OUTPUT/f'hubbard_sizes_{mode}.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(output,indent=2),encoding='utf-8')
    temporary.replace(target)
    print(mode, [(row['shape'],row['coupling'],round(row['mean'],7)) for row in means])


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description='Full grand-canonical Hubbard spectra in particle-number and momentum sectors.')
    parser.add_argument('mode',choices=('smoke','full'))
    main(parser.parse_args().mode)
