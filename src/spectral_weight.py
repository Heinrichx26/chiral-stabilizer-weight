import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.special import rel_entr
from scipy.stats import binom
from threadpoolctl import threadpool_limits

from chiral_resources import PAULI, paulis, stabilizers, tensor
from matching_energy import optimal_matching
from phase_comparison import matrix_blocks, real_space


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'results'/'energy'


def finite_tail(size, repetitions, generator):
    labels, matrices, anticommutation = paulis(size)
    states = stabilizers(size)
    expectations = np.einsum('bi,pij,bj->bp', states.conj(), matrices, states).real
    candidates = [index for index, label in enumerate(labels) if 0 < sum(tag != 0 for tag in label) <= 2]
    worst_log_ratio = -np.inf
    worst_tilt_ratio = -np.inf
    maximum_commutator_norm_ratio = 0.
    minimum_rate = np.inf
    tested_edges = 0
    for _ in range(repetitions):
        selected = generator.choice(candidates,min(9,len(candidates)),replace=False)
        weights = generator.integers(1,8,len(selected))*generator.choice((-1,1),len(selected))/4
        hamiltonian = np.einsum('p,pij->ij',weights,matrices[selected])
        levels, vectors = np.linalg.eigh(hamiltonian)
        threshold = float(np.min(expectations[:,selected] @ weights))
        total = float(np.sum(abs(weights)))
        degree = float(np.max(anticommutation[np.ix_(selected,selected)] @ abs(weights)))
        if threshold-levels[0] < 1e-9 or degree == 0:
            continue
        budget = total+threshold
        minimum_rate = min(minimum_rate, (threshold-levels[0])**2/(2*budget*degree))
        probabilities = abs(states.conj() @ vectors)**2
        for position in range(len(levels)):
            if levels[position] >= threshold-1e-9:
                break
            mask = levels <= levels[position]+1e-12
            deficit = threshold-levels[position]
            actual = float(np.max(np.sum(probabilities[:,mask], axis=1)))
            worst_log_ratio = max(worst_log_ratio,math.log(actual)+deficit**2/(2*budget*degree))
            tested_edges += 1
        for scaled in (.08,.25,.6,.9):
            inverse = scaled/degree
            actual = float(np.max(probabilities @ np.exp(-inverse*(levels-threshold))))
            worst_tilt_ratio = max(worst_tilt_ratio,math.log(actual)-budget*degree*inverse**2/2)
            forward = expm(inverse*hamiltonian/2)
            backward = expm(-inverse*hamiltonian/2)
            for term in selected:
                ratio = np.linalg.norm(forward @ matrices[term] @ backward,2)*(1-scaled)
                maximum_commutator_norm_ratio = max(maximum_commutator_norm_ratio,float(ratio))
    assert tested_edges > 0 and worst_log_ratio <= 2e-11 and worst_tilt_ratio <= 2e-11
    assert maximum_commutator_norm_ratio <= 1+1e-11
    return dict(size=size,states=len(states),hamiltonians=repetitions,spectral_edges=tested_edges,
                maximum_log_tail_ratio=worst_log_ratio,maximum_log_laplace_ratio=worst_tilt_ratio,
                maximum_dressing_norm_ratio=maximum_commutator_norm_ratio,minimum_positive_ground_exponent=minimum_rate)


def local_tests(states):
    field = (PAULI[1]+PAULI[2])/np.sqrt(2)
    reference = np.array([1,np.exp(1j*np.pi/4)])/np.sqrt(2)
    plus = np.array([1,1j])/np.sqrt(2)
    minus = plus.conj()
    wall_cost = 2.
    pair_labels = [np.kron(left,right) for left,right in itertools.product((plus,minus),repeat=2)]
    hamiltonian = np.zeros((8,8),complex)
    for index,label in enumerate(pair_labels):
        operator = -field if index==0 else -field.conj() if index==3 else (1+wall_cost)*PAULI[0]
        hamiltonian += np.kron(np.outer(label,label.conj()),operator)
    cat = (np.kron(pair_labels[0],reference)+np.kron(pair_labels[-1],reference.conj()))/np.sqrt(2)
    levels, vectors = np.linalg.eigh(hamiltonian)
    threshold = np.min(np.einsum('ai,ij,aj->a',states.conj(),hamiltonian,states).real)
    weights = abs(states.conj() @ vectors[:,levels<-.99])**2
    expected_overlap = math.cos(np.pi/8)**2
    assert np.max(abs(cat.imag)) < 1e-13 and np.linalg.norm(hamiltonian@cat+cat) < 1e-12
    assert abs(levels[0]+1)<1e-12 and abs(threshold+1/np.sqrt(2))<1e-11
    assert abs(np.max(weights.sum(axis=1))-expected_overlap)<1e-11
    real_fidelity = float(np.max(abs(states.conj() @ cat)**2))
    assert expected_overlap/2-1e-12 <= real_fidelity <= expected_overlap+1e-12
    transverse = tensor((PAULI[1],PAULI[0],PAULI[0]))+tensor((PAULI[0],PAULI[1],PAULI[0]))
    field_scan = []
    for strength in np.linspace(-wall_cost/4,wall_cost/4,9):
        coupled = hamiltonian-strength*transverse
        finite_threshold = float(np.min(np.einsum('ai,ij,aj->a',states.conj(),coupled,states).real))
        finite_ground = float(np.linalg.eigvalsh(coupled)[0])
        assert np.max(abs(coupled.imag)) < 1e-13
        assert abs(finite_threshold-threshold)<1e-12 and finite_ground<=levels[0]+1e-12
        field_scan.append(dict(strength=float(strength),threshold=finite_threshold,ground=finite_ground))
    return dict(states=len(states),ground=float(levels[0]),stabilizer=float(threshold),real_cat_residual=float(np.max(abs(cat.imag))),
                ground_dimension=int(np.sum(levels<-.99)),squared_ground_space_overlap=float(np.max(weights.sum(axis=1))),real_fidelity=real_fidelity,
                all_energies=np.round(levels,10).tolist(),transverse_field=field_scan)


def sector_fluxes(mesh):
    onsite, bonds = matrix_blocks('chern',0)
    coordinates = 2*np.pi*np.arange(mesh)/mesh
    horizontal, vertical = np.meshgrid(coordinates,coordinates,indexing='ij')
    charges = []
    for conjugated in (False,True):
        bloch = np.broadcast_to(onsite.conj() if conjugated else onsite,(mesh,mesh,2,2)).astype(complex).copy()
        for shift,bond in bonds.items():
            phase = np.exp(1j*(shift[0]*horizontal+shift[1]*vertical))[:,:,None,None]
            forward = phase*(bond.conj() if conjugated else bond)
            bloch += forward+forward.conj().swapaxes(-1,-2)
        frames = np.linalg.eigh(bloch)[1][:,:,:,0]
        links = [np.sum(frames.conj()*np.roll(frames,-1,axis=axis),axis=-1) for axis in (0,1)]
        plaquette = links[0]*np.roll(links[1],-1,axis=0)*np.roll(links[0].conj(),-1,axis=1)*links[1].conj()
        assert abs(plaquette).min()>.65 and np.max(abs(np.angle(plaquette)))<1
        charges.append(float(np.sum(np.angle(plaquette))/(2*np.pi)))
    assert np.allclose(sorted(charges),[-1,1],rtol=0,atol=1e-12)
    return charges


def dressed_selection():
    identity, pauli_x, pauli_y, pauli_z = PAULI
    observable = np.kron(pauli_z,identity)
    charge = observable+np.kron(identity,pauli_z)
    exchange = (np.kron(pauli_x,pauli_x)+np.kron(pauli_y,pauli_y))/2
    matrix = expm(-.347j*exchange) @ expm(.174j*observable)
    assert np.linalg.norm(charge@matrix-matrix@charge)<1e-13
    _, words, _ = paulis(2)
    pulled_back = matrix.conj().T@observable@matrix
    coefficients = np.einsum('pij,ji->p',words,pulled_back).real/4
    norm = float(np.sum(abs(coefficients)))
    assert np.linalg.norm(np.einsum('p,pij->ij',coefficients,words)-pulled_back)<1e-12 and norm>1.1
    estimates = []
    for occupation in (1,2):
        trial = matrix.conj().T @ np.eye(4)[:,occupation]
        individual = np.einsum('i,pij,j->p',trial.conj(),words,trial).real
        prob_positive = float(np.sum(abs(coefficients)*(1+np.sign(coefficients)*individual))/(2*norm))
        estimate = norm*(2*prob_positive-1)
        assert abs(estimate-(1 if occupation==1 else -1))<1e-13
        estimates.append(prob_positive)
    errors = []
    for copies in (1,3,9,27,81):
        below = float(binom.cdf(copies//2,copies,estimates[0]))
        above = float(binom.sf(copies//2,copies,estimates[1]))
        errors.append(dict(copies=copies,positive_miss=below,negative_false=above))
    assert all(earlier['positive_miss']>later['positive_miss'] for earlier,later in zip(errors,errors[1:]))
    return dict(coefficient_norm=norm,number_of_paulis=int(np.sum(abs(coefficients)>1e-12)),
                positive_outcome=estimates,selection_errors=errors)


def mode_minima(matrix):
    ground = float(np.sum(np.minimum(np.linalg.eigvalsh(matrix),0)))
    kernel = np.block([[matrix.imag,matrix.real],[-matrix.real,matrix.imag]])
    threshold = float(optimal_matching(kernel)+np.trace(matrix).real/2)
    return ground,threshold


def square_weights(side):
    matrix = real_space(side,'chern',0)
    kernel = np.block([[matrix.imag,matrix.real],[-matrix.real,matrix.imag]])
    weights = abs(kernel)/2
    rows = weights.sum(axis=1)
    edges = np.triu(weights>1e-11,1)
    degree = float((rows[:,None]+rows[None,:]-2*weights)[edges].max())
    threshold = float(optimal_matching(kernel))
    budget = float(np.sum(weights[edges])+threshold)
    assert np.allclose([threshold/side**2,budget/side**2,degree],[-1,4,4.5],rtol=0,atol=1e-12)
    return dict(side=side,modes=2*side**2,energy_threshold=threshold,budget=budget,degree=degree)


def flagged_band(side,exhaustive,generator):
    cells = side**2
    twist = (.41,.63)
    matrix = real_space(side,'chern',0,twist)
    ground,threshold = mode_minima(matrix)
    links = [(side*row+column, side*((row+1)%side)+column) for row,column in np.ndindex(side,side)]
    links += [(side*row+column,side*row+(column+1)%side) for row,column in np.ndindex(side,side)]
    labels = list(itertools.product((0,1),repeat=cells)) if exhaustive else [(value,)*cells for value in (0,1)]
    if not exhaustive:
        labels += [tuple(generator.integers(0,2,cells)) for _ in range(48)]
    errors, margins = [], []
    for pattern in labels:
        modes = np.repeat(pattern,2)
        split = np.where(modes[:,None]==modes[None,:],matrix,0)
        conjugate = np.where(modes[:,None]==1,split.conj(),split)
        local_ground,local_threshold = mode_minima(conjugate)
        cut_ground,cut_threshold = mode_minima(split)
        errors.append(max(abs(local_ground-cut_ground),abs(local_threshold-cut_threshold)))
        walls = sum(pattern[left]!=pattern[right] for left,right in links)
        added = 2*walls
        margins.append(min(local_ground+added-ground,local_threshold+added-threshold)-walls)
    assert max(errors)<1e-10 and min(margins)>-1e-10
    return dict(side=side,patterns=len(labels),all_patterns=exhaustive,twist=list(twist),
                electronic_ground=ground,stabilizer_threshold=threshold,gap_per_cell=(threshold-ground)/cells,
                maximum_cut_residual=max(errors),minimum_wall_margin=float(min(margins)))


def main(mode):
    if mode=='full':
        assert json.loads((RESULTS/'spectral_weight_smoke.json').read_text())['passed']
    generator = np.random.default_rng(84019)
    with threadpool_limits(limits=1):
        sizes = (2,) if mode=='smoke' else (2,3)
        checks = [finite_tail(size,6 if mode=='smoke' else 96,generator) for size in sizes]
        control = local_tests(stabilizers(3))
        bands = [flagged_band(2,True,generator)]
        if mode=='full':
            bands.extend([flagged_band(3,True,generator),flagged_band(4,False,generator)])
        cherns = sector_fluxes(16 if mode=='smoke' else 64)
        selection = dressed_selection()
        parent_weights = [square_weights(side) for side in ((3,) if mode=='smoke' else (3,4,6))]
    density = .30
    honeycomb = dict(deficit_per_spin=density,total_per_spin=1.8,budget_per_spin=1.3,degree=7.,
                     asymptotic_rate_floor=density**2/(2*1.3*7),tolerance=.001)
    product_overlap = math.cos(np.pi/8)**2
    product = []
    for size in (1,2,4,8,16,32,64,128):
        product.append(dict(size=size,ground_overlap=product_overlap**size,
                            spectral_upper=np.exp(-size*(np.sqrt(2)-1)**2/2)))
    rates = []
    for deficit in np.linspace(.002,.40,11 if mode=='smoke' else 200):
        population = product_overlap+deficit/(2*math.sqrt(2))
        rate = float(rel_entr(population,product_overlap)+rel_entr(1-population,1-product_overlap))
        rates.append(dict(deficit=float(deficit),binomial=rate,universal=deficit**2/2))
    assert all(row['binomial'] >= row['universal'] for row in rates)
    assert 1 < rates[0]['binomial']/rates[0]['universal'] < 1.003
    honeycomb['finite_edge'] = [dict(spins=2*side**2,weight_upper=math.exp(-2*side**2*honeycomb['asymptotic_rate_floor']))
                                for side in range(6,29,2 if mode=='full' else 4)]
    record=dict(mode=mode,passed=True,finite=checks,real_example=control,conjugate_bands=bands,
                uniform_sector_cherns=cherns,dressed_selection=selection,square_weights=parent_weights,honeycomb=honeycomb,
                product_field=product,binomial_rates=rates,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (RESULTS/f'spectral_weight_{mode}.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')
    print(mode, 'checked spectral edges',sum(row['spectral_edges'] for row in checks),
          'control states',control['states'],'flag patterns',sum(row['patterns'] for row in bands))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Test finite stabilizer spectral bounds and conjugate ground sectors.')
    parser.add_argument('mode',choices=('smoke','full'))
    main(parser.parse_args().mode)
