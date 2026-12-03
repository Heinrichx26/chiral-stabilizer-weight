import argparse
import json
from pathlib import Path

import numpy as np

from hubbard_cluster import hopping
from matching_energy import optimal_matching
from projector_bands import fields, fourier_box, periodic_grid, SCALE

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results' / 'energy'


def run(mode):
    side = 96 if mode == 'smoke' else 768
    trig = periodic_grid(side)
    vector = fields('square', side, *trig)[0]
    normal = vector / np.linalg.norm(vector, axis=0)
    centers = fourier_box(normal, side, *trig)
    error = 20*np.pi**2/(3*side**2) + 6/SCALE
    tail = np.sqrt(max(0., 1 - np.sum(np.maximum(0., abs(centers)-error)**2) + 1e-12))
    center = 12
    onsite_floor = (1 - abs(centers[center,1,0]) - error)/2
    same_ceiling = max(np.max(abs(np.delete(centers[:,1,:],center,axis=0)))+error, tail)/2
    cross_ceiling = max(np.max(abs(centers[:,0,:]))+error, tail)/2
    margin = min(onsite_floor-same_ceiling, .5-cross_ceiling)
    chemical = np.floor(1000*margin - 1e-7)/1000
    assert 0 < chemical < margin < .5
    sizes = [4] if mode=='smoke' else [6,8]
    finite = []
    for length in sizes:
        matrix = hopping((length,length),[0.,0.])
        energies,frame = np.linalg.eigh(matrix)
        projector = frame[:,energies>0] @ frame[:,energies>0].conj().T
        shifted = projector - chemical*np.eye(len(matrix))
        kernel = np.block([[shifted.imag,shifted.real],[-shifted.real,shifted.imag]])
        stabilizer = optimal_matching(kernel) + np.trace(shifted).real/2
        assert abs(stabilizer)<1e-9
        finite.append({'side':length,'vacuum_threshold':stabilizer})
    count = 2*chemical/(1-chemical)
    output = {'mode':mode,'mesh':side,'onsite_floor':onsite_floor,'same_ceiling':same_ceiling,
              'cross_ceiling':cross_ceiling,'margin_floor':margin,'chemical':chemical,
              'gates_per_particle':count,'one_third_floor':count/3,'finite':finite}
    (RESULTS/f'projected_filling_{mode}.json').write_text(json.dumps(output,indent=2))
    print(output)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('smoke','full'))
    run(parser.parse_args().mode)
