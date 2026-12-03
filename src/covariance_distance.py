import argparse
import json
import math
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.optimize import minimize_scalar
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results' / 'energy'


def signed_matching(kernel):
    graph = nx.Graph()
    for row, col in zip(*np.nonzero(np.triu(kernel, 1))):
        graph.add_edge(int(row), int(col), weight=abs(float(kernel[row, col])))
    dimer = np.zeros_like(kernel)
    for row, col in nx.max_weight_matching(graph):
        dimer[row, col] = np.sign(kernel[row, col])
        dimer[col, row] = -dimer[row, col]
    return dimer


def optimize(gamma, iterations, cells):
    mixed = np.zeros_like(gamma)
    best_lower = 0.
    best_kernel = mixed.copy()
    best_upper = np.linalg.svd(gamma, compute_uv=False).sum()/2
    for step in range(iterations):
        values, frame = np.linalg.eigh(1j * (gamma - mixed))
        smoothing = .15 / (1 + step/10)**.8
        kernel = ((frame * (values / np.hypot(values, smoothing))) @ frame.conj().T).imag
        dimer = signed_matching(kernel)
        dual = np.sum(kernel * (gamma-dimer))/2
        if dual > best_lower:
            best_lower = dual
            best_kernel = kernel.copy()
        direction = dimer - mixed

        def objective(fraction):
            spectrum = np.linalg.eigvalsh(1j * (gamma - mixed - fraction * direction))
            return np.hypot(spectrum, smoothing).sum()

        fraction = minimize_scalar(objective, bounds=(0.,1.), method='bounded').x
        mixed += fraction * direction
        best_upper = min(best_upper, np.linalg.svd(gamma-mixed, compute_uv=False).sum()/2)
        if best_upper - best_lower < .0005*cells:
            break
    scale = 2**20
    integer = np.rint(scale*(best_kernel-best_kernel.T)/2).astype(np.int64)
    gram = integer.T @ integer
    nearest = np.rint(np.linalg.eigvalsh(gram.astype(float))[-1]).astype(np.int64)
    denominator = max(scale, math.isqrt(max(0,int(nearest)))+2)
    def is_contraction(bound):
        block = (bound**2*np.eye(len(integer), dtype=np.int64)-gram).astype(object)
        previous = 1
        while len(block)>1:
            pivot = block[0,0]
            if pivot<=0:
                return False
            block = (pivot*block[1:,1:]-np.outer(block[1:,0],block[0,1:]))//previous
            previous = pivot
        return block[0,0]>0
    if not is_contraction(denominator):
        denominator = 1 + math.isqrt(int(np.max(np.abs(gram).sum(axis=1))))
    kernel = integer / denominator
    graph = nx.Graph()
    graph.add_weighted_edges_from((int(row),int(col),abs(int(integer[row,col])))
                                  for row,col in zip(*np.nonzero(np.triu(integer,1))))
    weight = sum(abs(int(integer[row,col])) for row,col in nx.max_weight_matching(graph))/denominator
    lower = (np.sum(gamma*kernel)/2-weight-1e-9)/cells
    upper = (np.linalg.svd(gamma-mixed, compute_uv=False).sum()/2+1e-9)/cells
    assert lower <= upper + 1e-10
    indices = np.triu_indices(len(gamma),1)
    return {'lower': lower, 'upper': upper, 'steps': step+1,'witness_upper_triangle': integer[indices].tolist(),
            'witness_denominator': denominator, 'matching_weight': weight}


def run(mode):
    data = json.loads((RESULTS/f'thermal_natural_noise_{mode}.json').read_text())
    rows = []
    for row in data['rows']:
        if row['beta'] not in (2.,5.):
            continue
        cells = row['cells']
        gamma = np.zeros((4*cells,4*cells))
        gamma[np.triu_indices(4*cells,1)] = row['gamma_upper']
        gamma -= gamma.T.copy()
        record = optimize(gamma, 40 if mode=='smoke' else 420, cells)
        record.update({'beta': row['beta'], 'cells': cells,'natural': row['exact_gates_per_cell']})
        indices = np.triu_indices(len(gamma), 1)
        modes = len(gamma)//2
        weights = 1+abs(indices[0]%modes-indices[1]%modes)
        flip = data['design']['readout_bit_flip_probability']
        error = data['design']['readout_calibration_error']
        visibility = (1-2*flip)**weights
        calibration = np.maximum((1-2*(flip-error))**weights/visibility-1,
                                 1-(1-2*(flip+error))**weights/visibility)
        coeff = np.asarray(record['witness_upper_triangle'])/record['witness_denominator']
        systematic = min(abs(coeff)@calibration,math.sqrt(modes)*np.linalg.norm(coeff*calibration))
        readout = []
        for item in row['readout']:
            shots = item['shots_per_setting_per_batch']
            mean = 2*np.asarray(item['first']['validation_plus'])/shots-1
            value = (coeff/visibility)@mean - record['matching_weight']
            error_bar = np.linalg.norm(coeff/visibility)*math.sqrt(2*math.log(1/data['pointwise_failure_probability'])/shots)
            readout.append({'shots_per_setting':shots,'estimate_per_cell':value/cells,
                            'statistical_per_cell':error_bar/cells,'systematic_per_cell':systematic/cells,
                            'lower_per_cell':max(0.,value-error_bar-systematic-1e-10)/cells})
        record['readout'] = readout
        assert record['lower']+.0001 >= record['natural']
        rows.append(record)
        print(row['beta'], record['lower'], record['upper'], record['steps'])
    (RESULTS/f'covariance_distance_{mode}.json').write_text(json.dumps({'mode':mode,'rows':rows},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('smoke','full'))
    with threadpool_limits(limits=1):
        run(parser.parse_args().mode)
