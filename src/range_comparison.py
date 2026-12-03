import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import roots_legendre

from fixed_range_check import extrema


OUTPUT = Path(__file__).resolve().parents[1] / 'results' / 'energy'


@lru_cache(None)
def quadrature(order):
    nodes, weights = roots_legendre(order)
    parameter = (1+nodes)/2
    momentum = np.pi*parameter**3
    weights = 1.5*weights*parameter**2
    loss = 2*np.sin(momentum/2)**2
    sine = np.sin(momentum)**2
    return np.add.outer(loss,loss),np.add.outer(sine,sine),np.outer(weights,weights)


def cost(power, mass, transverse, order):
    level, sine, weights = quadrature(order)
    longitudinal = level**power - mass
    tangential = transverse**2*sine
    norm = np.sqrt(tangential + longitudinal**2)
    difference = norm-longitudinal
    positive = longitudinal >= 0.
    difference[positive] = tangential[positive]/(norm[positive]+longitudinal[positive])
    return float(np.sum(weights*difference))/2


def candidate(power, target, mass):
    def precision(transverse):
        return extrema(power,mass,transverse)['gap_over_derivative']/target - 1.
    right = .005
    while right < 1.9 and precision(right)<0:
        right *= 1.8
    if precision(right)<0:
        return None
    transverse = brentq(precision, 0., right, xtol=1e-22,rtol=2e-13)
    extrema_record = extrema(power,mass,transverse)
    assert abs(extrema_record['gap_over_derivative']/target-1) < 2e-8
    return transverse,extrema_record['max_directional_derivative_J'],extrema_record['single_particle_gap_J']


def optimize(power, target, mode):
    scale = extrema(power,.1,0.)['max_directional_derivative_J']
    lower,upper = math.log(target*scale*1.0005), math.log(.98)
    coarse, fine = (48,112) if mode=='smoke' else (128,352)
    @lru_cache(None)
    def objective(logmass):
        mass = math.exp(logmass)
        shape = candidate(power,target,mass)
        if shape is None:
            return 1.
        return cost(power,mass,shape[0],coarse)/shape[1]
    points = np.linspace(lower,upper,17)
    winner = min(range(len(points)),key=lambda index:objective(points[index]))
    bracket=(points[max(0,winner-1)],points[min(len(points)-1,winner+1)])
    trial = minimize_scalar(lambda value:math.log(objective(value)),bounds=bracket,method='bounded',options={'xatol':3e-5})
    logmass = min([trial.x,points[winner]],key=objective)
    mass = math.exp(logmass)
    transverse,speed,gap = candidate(power,target,mass)
    estimates = [cost(power,mass,transverse,order)/speed for order in (fine,2*fine)]
    assert abs(estimates[1]-estimates[0])< (2e-3 if mode=='smoke' else 3e-4)*estimates[1]
    assert (2 if power==1 else 5)-mass > (0.5 if power==1 else 2)+transverse/2
    return dict(power=power,x=gap/speed,mass=mass,transverse=transverse,gap=gap,speed=speed,
                y=estimates[-1],refinement=abs(estimates[-1]-estimates[0]),orders=[fine,2*fine])


def main(mode):
    small = mode=='smoke'
    if not small:
        assert json.loads((OUTPUT/'range_comparison_smoke.json').read_text())['passed']
    targets = [.001] if small else [1e-9,1e-8,1e-7,1e-6,1e-5,.0001,.0003,.001,.003,.01,.03]
    pairs=[]
    for target in targets:
        axial, square = [optimize(power,target,mode) for power in (1,2)]
        pairs.append(dict(target=target,axial=axial,two=square,ratio=square['y']/axial['y']))
    result=dict(mode=mode,passed=True,pairs=pairs)
    (OUTPUT/f'range_comparison_{mode}.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(mode,'range-two to axial costs',[(row['target'],round(row['ratio'],5)) for row in pairs])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Compare two explicit range families at identical physical gap ratios.')
    parser.add_argument('mode',choices=('smoke','full'))
    main(parser.parse_args().mode)
