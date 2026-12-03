import argparse
import json
import math
from pathlib import Path

import numpy as np
from mpmath import iv
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

from hubbard_cluster import hopping, sector_matrix


OUTPUT = Path(__file__).resolve().parents[1] / 'results' / 'energy'


def main(mode):
    small = mode == 'smoke'
    if not small:
        assert json.loads((OUTPUT / 'twist_gap_smoke.json').read_text())['passed']
    mesh = 24 if small else 64
    couplings = np.array([-.125, 0., .125]) if small else np.arange(-1., 2.01, .25)
    angles = 2 * np.pi * np.arange(mesh) / mesh
    iv.dps = 32
    for index, angle in enumerate(angles):
        exact = 2 * iv.pi * index / mesh
        root = np.exp(1j * angle)
        assert max(float(abs(iv.mpf(value)-reference).b) for value,reference in
                   ((root.real,iv.cos(exact)),(root.imag,iv.sin(exact)))) < 2e-15
    min_gap = np.full(len(couplings), np.inf)
    maximum_error = 0.
    with threadpool_limits(limits=1):
        for horizontal in angles:
            for vertical in angles:
                bare, onsite = sector_matrix(hopping((2,2),(horizontal,vertical)),4)
                for index, coupling in enumerate(couplings):
                    matrix = bare + np.diag(coupling*onsite)
                    spectrum,frame = eigh(matrix,check_finite=False)
                    min_gap[index] = min(min_gap[index],spectrum[1]-spectrum[0])
                    defect = np.linalg.norm(frame.conj().T@frame-np.eye(len(spectrum)), 'fro')
                    residual = np.linalg.norm(matrix@frame-frame*spectrum, 'fro')
                    maximum_error = max(maximum_error, residual+32*defect)
    assert maximum_error < 1e-8
    floor = float(np.min(min_gap)) - 8*(355/113)/mesh - float(np.max(np.diff(couplings))) - 1e-6
    assert floor > 0
    result=dict(mode=mode,passed=True,mesh=mesh,couplings=couplings.tolist(),sampled_gaps=min_gap.tolist(),
                min_gap_floor=math.floor(floor*1e5)/1e5,max_residual_estimate=maximum_error)
    (OUTPUT / f'twist_gap_{mode}.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(mode,'uniform four-cell gap floor',result['min_gap_floor'],'J')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description='Enclose the half-filled four-cell neutral gap between twists and interaction values.')
    parser.add_argument('mode',choices=('smoke','full'))
    main(parser.parse_args().mode)
