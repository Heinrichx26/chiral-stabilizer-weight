import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import eigsh
from threadpoolctl import threadpool_limits

from hubbard_cluster import hopping
from hubbard_sizes import hops


OUTPUT = Path(__file__).resolve().parents[1] / 'results' / 'energy'


def lift(one_body, basis, occupations):
    diagonal = np.arange(len(basis))
    rows, columns, data = [diagonal], [diagonal], [occupations @ one_body.diagonal().real]
    for target, source in zip(*np.nonzero(np.tril(one_body, -1))):
        selected, final, signs = hops(basis, int(target), int(source))
        mapped = np.searchsorted(basis, final)
        values = one_body[target, source] * signs
        rows.extend((mapped, selected))
        columns.extend((selected, mapped))
        data.extend((values, values.conj()))
    matrix = coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(columns))),
                        shape=(len(basis), len(basis))).tocsr()
    matrix.eliminate_zeros()
    return matrix


def scan(job):
    shape, coupling, mesh = job
    cells = int(np.prod(shape))
    states = np.arange(4**cells, dtype=np.int32)
    basis = states[np.bitwise_count(states.astype(np.uint32)) == cells]
    occ = (basis[:, None] >> np.arange(2*cells)) & 1
    interaction = ((occ[:, ::2]-.5)*(occ[:, 1::2]-.5)).sum(axis=1)
    started = time.monotonic()
    with threadpool_limits(limits=1):
        origin = hopping(shape, (0, 0))
        parts = []
        for axis in range(2):
            twist = np.zeros(2)
            twist[axis] = np.pi
            cosine = (origin-hopping(shape, twist))/2
            twist[axis] = np.pi/2
            sine = hopping(shape, twist)-origin+cosine
            parts.append((cosine, sine))
        bulk = origin-parts[0][0]-parts[1][0]
        base = lift(bulk, basis, occ) + diags(coupling*interaction)
        lifted = [(lift(cosine, basis, occ), lift(sine, basis, occ)) for cosine, sine in parts]
        nodes = 2*np.pi*np.arange(mesh)/mesh
        factors = [[np.cos(angle)*cosine+np.sin(angle)*sine for angle in nodes] for cosine, sine in lifted]
        assert np.max(np.abs(bulk+sum(np.cos(.71)*cosine+np.sin(.71)*sine for cosine,sine in parts)-hopping(shape,(.71,.71)))) < 2e-14
        frames = np.empty((mesh,mesh,len(basis)), complex)
        gaps, residuals = [], []
        rng = np.random.default_rng(7312)
        anchor = rng.standard_normal(len(basis))+1j*rng.standard_normal(len(basis))
        anchor /= np.linalg.norm(anchor)
        for horizontal, vertical in np.ndindex(mesh,mesh):
            matrix = base+factors[0][horizontal]+factors[1][vertical]
            start = anchor if not (horizontal or vertical) else .15*anchor+frames[horizontal,vertical-1] if vertical else .15*anchor+frames[horizontal-1,0]
            levels, modes = eigsh(matrix,k=2,which='SA',v0=start,tol=2e-9,ncv=22)
            order = np.argsort(levels)
            frames[horizontal,vertical]=modes[:,order[0]]
            gaps.append(float(levels[order[1]]-levels[order[0]]))
            residuals.append(float(np.max(np.linalg.norm(matrix@modes-modes*levels,axis=0))))
            if coupling==0:
                bands=np.linalg.eigvalsh(hopping(shape,(nodes[horizontal],nodes[vertical])))
                assert abs(levels[order[0]]-bands[:cells].sum()) < 5e-8
        horizontal = np.einsum('abi,abi->ab',frames.conj(),np.roll(frames,-1,axis=0))
        vertical = np.einsum('abi,abi->ab',frames.conj(),np.roll(frames,-1,axis=1))
        phases=np.angle(horizontal*np.roll(vertical,-1,axis=0)*np.roll(horizontal,-1,axis=1).conj()*vertical.conj())
        chern = float(phases.sum()/(2*np.pi))
    result=dict(shape=list(shape),coupling=coupling,mesh=mesh,dimension=len(basis),chern=chern,
                minimum_link=float(min(abs(horizontal).min(),abs(vertical).min())), maximum_flux=float(abs(phases).max()),
                sampled_gap=min(gaps),max_residual=max(residuals),elapsed_s=time.monotonic()-started)
    assert result['minimum_link'] > 1e-6 and abs(chern-round(chern)) < 1e-10 and result['max_residual'] < 1e-6
    return result


def main(mode):
    target = OUTPUT / f'hubbard_flux_scan_{mode}.json'
    if mode=='smoke':
        jobs=[((2,2),coupling,5) for coupling in (0,2,4)] + [((3,3),2,3)]
    else:
        smoke=json.loads((OUTPUT/'hubbard_flux_scan_smoke.json').read_text())
        assert smoke['passed']
        jobs=[((3,2),coupling,mesh) for coupling in (0,2,3,4) for mesh in (7,11)]
        jobs += [((3,3),coupling,mesh) for coupling in (2,4) for mesh in (5,7)]
    rows=[]
    with ProcessPoolExecutor(max_workers=min(3,os.cpu_count() or 1)) as workers:
        for row in workers.map(scan,jobs):
            rows.append(row)
            print(row['shape'],row['coupling'],row['mesh'],round(row['chern']),round(row['sampled_gap'],5),round(row['elapsed_s'],1),flush=True)
    if mode=='smoke':
        assert [round(row['chern']) for row in rows[:3]] == [-1,-1,0]
    else:
        for left,right in zip(rows[::2],rows[1::2]):
            assert left['shape']==right['shape'] and left['coupling']==right['coupling']
            assert round(left['chern'])==round(right['chern'])
    record=dict(mode=mode,passed=True,records=rows)
    temporary=target.with_suffix('.tmp')
    temporary.write_text(json.dumps(record,indent=2), encoding='utf8')
    temporary.replace(target)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Evaluate finite-torus many-body Chern numbers in a periodic seam gauge.')
    parser.add_argument('mode',choices=('smoke','full'))
    main(parser.parse_args().mode)
