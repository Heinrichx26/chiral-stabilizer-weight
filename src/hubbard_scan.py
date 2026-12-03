import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh
from threadpoolctl import threadpool_limits

from hubbard_cluster import hopping
from hubbard_sizes import BETA, hops, run_shape


OUTPUT = Path(__file__).resolve().parents[1] / 'results' / 'energy'
TWISTS = [[0, 0], [0, 1], [1, 0], [1, 1]]
COUPLINGS = [-2, -1, 0, 1, 2, 3, 4]


def ground_scan(shape, twists, couplings):
    volume = int(np.prod(shape))
    states = np.arange(4**volume, dtype=np.int32)
    basis = states[np.bitwise_count(states.astype(np.uint32)) == volume]
    occupations = (basis[:, None] >> np.arange(2 * volume)) & 1
    local = ((occupations[:, ::2] - .5) * (occupations[:, 1::2] - .5)).sum(axis=1)
    records = []
    with threadpool_limits(limits=1):
        for twist in twists:
            kinetic_one = hopping(shape, np.pi * np.array(twist))
            rows, columns, weights = [np.arange(len(basis))], [np.arange(len(basis))], [occupations @ kinetic_one.diagonal().real]
            for target, source in zip(*np.nonzero(np.tril(kinetic_one, -1))):
                chosen, final, signs = hops(basis, int(target), int(source))
                mapped = np.searchsorted(basis, final)
                assert np.array_equal(basis[mapped], final)
                values = signs * kinetic_one[target, source]
                rows.extend([mapped, chosen])
                columns.extend([chosen, mapped])
                weights.extend([values, values.conj()])
            kinetic = sparse.coo_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(columns))), shape=(len(basis), len(basis))).tocsr()
            assert np.max(abs((kinetic - kinetic.getH()).data), initial=0.) < 1e-12
            rng = np.random.default_rng(1201)
            for coupling in couplings:
                hamiltonian = kinetic + sparse.diags(coupling * local)
                start = rng.standard_normal(len(basis)) + 1j * rng.standard_normal(len(basis))
                eigenvalues, vectors = eigsh(hamiltonian, k=2, which='SA', tol=2e-10, v0=start)
                order = np.argsort(eigenvalues)
                energies, vectors = eigenvalues[order], vectors[:, order]
                residual = np.max(np.linalg.norm(hamiltonian @ vectors - vectors * energies, axis=0))
                expectation = (vectors[:, 0].conj() @ (kinetic @ vectors[:, 0])).real / volume
                assert residual < 5e-8 and abs(expectation - (energies[0] - coupling * (abs(vectors[:, 0])**2 @ local)) / volume) < 1e-9
                if coupling == 0:
                    expected = np.linalg.eigvalsh(kinetic_one)[:volume].sum() / volume
                    assert abs(expectation - expected) < 1e-10
                records.append(dict(shape=list(shape), twist_pi=twist, coupling=coupling, energy=float(expectation),
                                    ground=float(energies[0]/volume), gap=float(np.diff(energies)[0]), residual=float(residual), dimension=len(basis)))
    return records


def main(mode):
    archive = json.loads((OUTPUT / f'hubbard_sizes_{mode}.json').read_text())
    if mode == 'smoke':
        thermal = run_shape(((2, 2), -2., TWISTS, 1))
        ground = ground_scan((2, 2), [[1, 1]], [0, 2])
        from hubbard_cluster import thermal as independent
        for row in thermal:
            check = independent((2, 2), np.pi * np.array(row['twists_pi']), -2., BETA)
            assert abs(row['energy'] - check['energy']) < 1e-11
        from hubbard_cluster import sector_matrix
        one = hopping((2, 2), [np.pi, np.pi])
        for row in ground:
            bare, onsite = sector_matrix(one, 4)
            exact = np.linalg.eigvalsh(bare + row['coupling'] * np.diag(onsite))
            assert abs(row['ground']*4-exact[0]) < 1e-10 and abs(row['gap'] - (exact[1]-exact[0])) < 2e-8
    else:
        assert json.loads((OUTPUT / 'hubbard_scan_smoke.json').read_text())['passed']
        thermal = [row for row in archive['thermal'] if row['shape'] == [4, 2]]
        missing = sorted(set(COUPLINGS) - {row['coupling'] for row in thermal})
        jobs = [((4, 2), float(coupling), TWISTS, 2) for coupling in missing]
        with ProcessPoolExecutor(max_workers=min(3, os.cpu_count() or 1)) as pool:
            for batch in pool.map(run_shape, jobs):
                thermal.extend(batch)
        ground = ground_scan((3, 3), [[.5, .5]], COUPLINGS)
    thermal.sort(key=lambda row: (row['coupling'], row['twists_pi']))
    result = dict(mode=mode, passed=True, beta=BETA, thermal=thermal, ground=ground)
    target = OUTPUT / f'hubbard_scan_{mode}.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2), encoding='utf8')
    temporary.replace(target)
    print(mode, len(thermal), 'grand-canonical traces,', len(ground), 'canonical ground energies')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Scan interacting bands on eight-cell tori and square clusters.')
    parser.add_argument('mode', choices=('smoke', 'full'))
    main(parser.parse_args().mode)
