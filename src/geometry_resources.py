import argparse
import json
import math
from pathlib import Path

import numpy as np
from mpmath import iv
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

from hubbard_cluster import hopping, sector_basis, sector_matrix
from matching_energy import optimal_matching


OUTPUT=Path(__file__).resolve().parents[1]/'results'/'energy'


def intervals(side):
    iv.dps=30
    edges=[1-iv.cos(iv.pi*index/side) for index in range(side+1)]
    cells=[iv.mpf([max(0,float(left.a)-1e-14), min(2,float(right.b)+1e-14)]) for left,right in zip(edges,edges[1:])]
    moment=iv.mpf(0)
    curvature=iv.mpf(0)
    for first,left in enumerate(cells):
        for second,right in enumerate(cells[:first+1]):
            weight=1 if first==second else 2
            product=left*right
            energy=iv.sqrt(1+2*product)
            curvature+=weight*(1-product)**2/energy**7
            moment+=weight*(1-left-right)/energy
    moment/=side**2
    curvature/=side**2
    floor=8/(9*iv.pi**2*curvature)
    return dict(moment=[math.floor(float(moment.a)*1e8-1)/1e8,math.ceil(float(moment.b)*1e8+1)/1e8],
                curvature=[math.floor(float(curvature.a)*1e8-1)/1e8,math.ceil(float(curvature.b)*1e8+1)/1e8],
                metric_floor=math.floor(float(floor.a)*1e6-1)/1e6)


def same_scales(side,points):
    momenta=np.pi*(np.arange(side)+.5)/side
    cosine=np.cos(momenta)
    mass=3-np.add.outer(cosine,cosine)
    sine=np.add.outer(np.sin(momenta)**2,np.sin(momenta)**2)
    charged_energy=np.sqrt(1+2*np.outer(1-cosine,1-cosine)).mean()
    rows=[]
    for parameter in np.linspace(0,1,points):
        perpendicular=parameter**2*sine
        trivial=float((perpendicular/(np.sqrt(mass**2+perpendicular)+mass)).mean())
        angle=np.pi*parameter/6
        topological=float(charged_energy-np.cos(angle))
        rows.append(dict(parameter=parameter,trivial=trivial,topological=topological))
    for parameter in (0.,.5,1.):
        angle=np.pi*parameter/6
        rotation=np.kron(np.eye(16),[[np.cos(angle/2),-np.sin(angle/2)],[np.sin(angle/2),np.cos(angle/2)]])
        charged=rotation@hopping((4,4),(0.,0.))@rotation.T
        kernel=np.block([[charged.imag,charged.real],[-charged.real,charged.imag]])
        assert abs(optimal_matching(kernel)/16 + np.cos(angle))<1e-12
    return rows


def renyi_example():
    charged=hopping((2,2),(np.pi,np.pi))
    modes=len(charged)
    cells=modes//2
    bare,_=sector_matrix(charged,cells)
    levels,frame=eigh(bare,subset_by_index=[0,0])
    state=np.zeros(2**modes,complex)
    states,_,_=sector_basis(modes,cells)
    state[states]=frame[:,0]
    indices=np.arange(len(state))
    fourth=second=0.
    for flip in indices:
        amplitudes=state.conj()*state[indices^flip]
        step=1
        while step<len(state):
            block=amplitudes.reshape(-1,2*step)
            first=block[:,:step].copy()
            first_minus=first-block[:,step:]
            block[:,:step]=first+block[:,step:]
            block[:,step:]=first_minus
            step*=2
        fourth+=np.sum(abs(amplitudes)**4)/len(state)
        second+=np.sum(abs(amplitudes)**2)/len(state)
    assert abs(second-1)<1e-12
    kernel=np.block([[charged.imag,charged.real],[-charged.real,charged.imag]])
    threshold=optimal_matching(kernel)/cells
    deficit=threshold-levels[0]/cells
    weight=np.abs(np.triu(kernel,1)).sum()/(2*cells)
    ratio=deficit/weight
    lower=-math.log1p(-ratio**2*(1-ratio**2)/2)
    exact=-math.log(fourth)
    assert 0<ratio<2**-.5 and lower<=exact
    return dict(cells=cells,modes=modes,threshold=threshold,deficit=deficit,weight=weight,m2=exact,
                floor=lower,fraction=lower/exact,twists=[np.pi,np.pi])


def resources():
    side,bits=512,42
    rotations=6*(1+2*math.log2(side))
    angle_error=math.pi/2**bits
    label_error=1e-6
    error=2/side+2*math.pi**2/(3*side**2)+6*side**2*rotations*angle_error+6*label_error
    assert .624110-error>.6193666
    return dict(side=side,bits=bits,rotations_per_cell=rotations,t_per_cell=56*bits*rotations,
                phase_readings=math.ceil(4*math.log(bits/label_error)),deficit_floor=.624110-error)


def main(mode):
    small=mode=='smoke'
    if not small:
        assert json.loads((OUTPUT/'geometry_resources_smoke.json').read_text())['passed']
    with threadpool_limits(limits=1):
        result=dict(mode=mode,passed=True,intervals=intervals(24 if small else 256),paths=same_scales(48 if small else 512,9 if small else 101),
                    renyi=renyi_example(),circuit=resources())
    assert 0<result['intervals']['metric_floor']<result['paths'][0]['topological']
    (OUTPUT/f'geometry_resources_{mode}.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(mode,result['intervals'],result['renyi'],result['circuit'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Bound the geometric energy, compare fixed-scale paths and calibrate resource witnesses.')
    parser.add_argument('mode',choices=('smoke','full'))
    main(parser.parse_args().mode)
