import argparse
import itertools
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits


OUTPUT = Path(__file__).resolve().parents[1] / 'results' / 'energy'
SIGMA = (np.array([[0,1],[1,0]]), np.array([[0,-1j],[1j,0]]), np.diag([1.,-1.]))


def hopping(shape, twists):
    cells = math.prod(shape)
    matrix = np.kron(np.eye(cells),-SIGMA[2]).astype(complex)
    for site in range(cells):
        position=np.unravel_index(site,shape)
        for axis,length in enumerate(shape):
            neighbor=list(position)
            neighbor[axis]=(position[axis]+1)%length
            destination=np.ravel_multi_index(tuple(neighbor),shape)
            phase=np.exp(1j*twists[axis]) if position[axis]==length-1 else 1.
            term=phase*(SIGMA[2]-1j*SIGMA[axis])/2
            left,right=slice(2*site,2*site+2),slice(2*destination,2*destination+2)
            matrix[left,right]+=term
            matrix[right,left]+=term.conj().T
    return matrix


@lru_cache(None)
def sector_basis(modes,filled):
    states=[sum(1<<index for index in indices) for indices in itertools.combinations(range(modes),filled)]
    index_of={state:index for index,state in enumerate(states)}
    onsite=np.array([sum(((state>>(2*cell)&1)-.5)*((state>>(2*cell+1)&1)-.5) for cell in range(modes//2)) for state in states])
    rows,columns,targets,sources,phases=[],[],[],[],[]
    for column,state in enumerate(states):
        for source in range(modes):
            if not (state>>source)&1:
                continue
            cleared=state^(1<<source)
            for target in range(modes):
                if (cleared>>target)&1:
                    continue
                parity=((state&((1<<source)-1)).bit_count()+(cleared&((1<<target)-1)).bit_count())%2
                rows.append(index_of[cleared|(1<<target)])
                columns.append(column)
                targets.append(target)
                sources.append(source)
                phases.append(1-2*parity)
    return np.array(states),onsite,tuple(np.asarray(values,dtype=int) for values in (rows,columns,targets,sources,phases))


def sector_matrix(one_particle,filled):
    states,onsite,(rows,columns,targets,sources,phases)=sector_basis(len(one_particle),filled)
    matrix=np.zeros((len(states),len(states)),complex)
    np.add.at(matrix,(rows,columns),phases*one_particle[targets,sources])
    return matrix, onsite


def thermal(shape,twists,coupling,beta):
    one_particle=hopping(shape,twists)
    modes=len(one_particle)
    cells=modes//2
    levels,bare_observable,populations=[],[],[]
    for filled in range(modes+1):
        bare,onsite=sector_matrix(one_particle,filled)
        spectrum,frame=eigh(bare+np.diag(coupling*onsite))
        levels.extend(spectrum)
        bare_observable.extend(spectrum-coupling*(onsite@np.abs(frame)**2))
        populations.extend([filled]*len(spectrum))
    weights=np.exp(-beta*np.array(levels)-logsumexp(-beta*np.array(levels)))
    measured=float(weights@bare_observable)/cells
    filling=float(weights@populations)/cells
    assert abs(filling-1)<1e-11
    free,basis=eigh(one_particle)
    fermi=1/(1+np.exp(beta*free))
    density=(basis*fermi)@basis.conj().T
    centered=np.mean([(density[2*cell,2*cell].real-.5)*(density[2*cell+1,2*cell+1].real-.5)-abs(density[2*cell,2*cell+1])**2 for cell in range(cells)])
    width=abs(coupling)/4 + coupling*centered
    logz=lambda inverse:float(np.logaddexp(0.,-inverse*free).sum())
    upper=min((logz(beta*(1-fraction))-logz(beta))/(beta*fraction*cells)+width/fraction for fraction in np.arange(1,101)/100)
    if coupling==0:
        upper=float(fermi@free)/cells
        assert abs(measured-upper)<1e-12
    assert measured <= upper+2e-12
    return dict(shape=list(shape),twists=twists,beta=beta,coupling=coupling,energy=measured,upper=upper,filling=filling)


def chern(shape,couplings,mesh):
    cells=math.prod(shape)
    dimension=len(sector_basis(2*cells,cells)[0])
    frames=np.empty((len(couplings),mesh,mesh,dimension),complex)
    gaps=np.full(len(couplings),np.inf)
    for first,second in itertools.product(range(mesh),repeat=2):
        twists=2*np.pi*np.array((first,second))/mesh
        bare,onsite=sector_matrix(hopping(shape,twists),cells)
        for index,coupling in enumerate(couplings):
            levels,basis=eigh(bare+np.diag(coupling*onsite),subset_by_index=[0,1])
            frames[index,first,second]=basis[:,0]
            gaps[index]=min(gaps[index],levels[1]-levels[0])
    output=[]
    for coupling,grid,gap in zip(couplings,frames,gaps):
        horizontal=np.sum(grid.conj()*np.roll(grid,-1,axis=0),axis=-1)
        vertical=np.sum(grid.conj()*np.roll(grid,-1,axis=1),axis=-1)
        overlap=min(abs(horizontal).min(),abs(vertical).min())
        flux=np.angle(horizontal*np.roll(vertical,-1,axis=0)*np.roll(horizontal.conj(),-1,axis=1)*vertical.conj())
        degree=float(flux.sum()/(2*np.pi))
        assert abs(degree-round(degree))<1e-10 and overlap>1e-5
        output.append(dict(coupling=coupling,mesh=mesh,chern=degree,minimum_sampled_gap=float(gap),
                           max_plaquette_phase=float(abs(flux).max()),min_link_magnitude=float(overlap)))
    return output


def main(mode):
    small=mode=='smoke'
    if not small:
        assert json.loads((OUTPUT/'hubbard_cluster_smoke.json').read_text())['passed']
    with threadpool_limits(limits=1):
        twists=[np.pi,np.pi]
        couplings=[0.,1.] if small else list(np.arange(-4.,4.01,.25))
        rows=[thermal((2,2),twists,coupling,5.) for coupling in couplings]
        if not small:
            prior=json.loads((OUTPUT/'centered_hubbard_full.json').read_text())['fock']
            for entry in prior:
                if entry['beta']==5:
                    sample=next(row for row in rows if row['coupling']==entry['coupling'])
                    assert abs(sample['energy']-entry['measured'])<2e-12
        chern_couplings=[0.,1.] if small else [-2.,-1.,0.,1.,2.,3.,4.]
        coarser=chern((2,2),chern_couplings,5 if small else 9)
        finer=chern((2,2),chern_couplings,7 if small else 17)
        assert all(abs(first['chern']-second['chern'])<1e-9 for first,second in zip(coarser,finer))
        assert abs(abs(finer[chern_couplings.index(0.)]['chern'])-1)<1e-9
    result=dict(mode=mode,passed=True,thermal=rows,coarser=coarser,finer=finer)
    (OUTPUT/f'hubbard_cluster_{mode}.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(mode,'C and sampled neutral gap',[(row['coupling'],round(row['chern']),round(row['minimum_sampled_gap'],4)) for row in finer])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Diagonalize centered Hubbard clusters and resolve the half-filled twist torus.')
    parser.add_argument('mode',choices=('smoke','full'))
    main(parser.parse_args().mode)
