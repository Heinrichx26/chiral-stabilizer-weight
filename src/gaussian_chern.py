import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import rel_entr


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'gaussian'
PAULI_X = np.array([[0, 1], [1, 0]], dtype=complex)
PAULI_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
PAULI_Z = np.diag([1., -1.]).astype(complex)


def bloch_matrices(kind, mass, length):
    axis = np.arange(length) * (2 * np.pi / length)
    momentum_x, momentum_y = np.meshgrid(axis, axis, indexing='ij')
    if kind == 'chiral':
        return (np.sin(momentum_x)[..., None, None] * PAULI_X
                + np.sin(momentum_y)[..., None, None] * PAULI_Z
                + (mass + np.cos(momentum_x) + np.cos(momentum_y))[..., None, None] * PAULI_Y)
    if kind == 'weak_dimer':
        return (np.sin(momentum_x)[..., None, None] * PAULI_X
                + np.cos(momentum_x)[..., None, None] * PAULI_Y)
    if kind == 'atomic':
        return np.broadcast_to(PAULI_Y, (length, length, 2, 2)).copy()
    raise ValueError(kind)


def plaquette_chern(vectors):
    overlaps = [np.einsum('...a,...a->...', vectors.conj(), np.roll(vectors, -1, axis=axis)) for axis in (0, 1)]
    link_x, link_y = [overlap / abs(overlap) for overlap in overlaps]
    face = link_x * np.roll(link_y, -1, axis=0) * np.roll(link_x.conj(), -1, axis=1) * link_y.conj()
    return float(np.angle(face).sum() / (2 * np.pi))


def many_body_direct(coefficients, beta):
    length = coefficients.shape[0]
    modes = length**2
    identity = np.eye(2, dtype=complex)
    majoranas = []
    for site in range(modes):
        for pauli in (PAULI_X, PAULI_Y):
            factors = [PAULI_Z] * site + [pauli] + [identity] * (modes-site-1)
            matrix = np.array([[1]], dtype=complex)
            for factor in factors:
                matrix = np.kron(matrix, factor)
            majoranas.append(matrix)
    labels = list(np.ndindex(length, length, 2))
    hamiltonian = np.zeros_like(majoranas[0])
    pairs = []
    for first, (row, column, mode) in enumerate(labels):
        for second in range(first + 1, len(labels)):
            other_row, other_column, other_mode = labels[second]
            delta = ((other_row - row) % length, (other_column - column) % length)
            amplitude = coefficients[delta + (mode, other_mode)].real
            product = 1j * majoranas[first] @ majoranas[second]
            hamiltonian += amplitude * product / 2
            pairs.append((first, second, product))
    levels, vectors = np.linalg.eigh(hamiltonian)
    weights = np.exp(-beta * (levels - levels.min()))
    density = (vectors * (weights / weights.sum())) @ vectors.conj().T
    moments = np.zeros((len(labels),len(labels)))
    for first, second, product in pairs:
        moments[first,second] = np.trace(density @ product).real
        moments[second,first] = -moments[first,second]
    return moments[:2].reshape(2,length,length,2).transpose(1,2,0,3)


def properties(kind, mass, length, beta, direct=False):
    hamiltonians = bloch_matrices(kind, mass, length)
    eigenvalues, vectors = np.linalg.eigh(hamiltonians)
    purity = np.sign(eigenvalues) if beta is None else np.tanh(beta * eigenvalues / 2)
    gamma_bloch = ((vectors * (1j * purity)[..., None, :]) @ vectors.conj().swapaxes(-1,-2))
    real_space = np.fft.ifft2(gamma_bloch, axes=(0,1))
    assert np.max(abs(real_space.imag)) < 1e-12
    real_space = real_space.real
    matrix_residual = 0.
    if direct:
        coefficients = np.fft.ifft2(-1j * hamiltonians, axes=(0,1))
        assert np.max(abs(coefficients.imag)) < 1e-12
        matrix_residual = float(np.max(abs(many_body_direct(coefficients, beta) - real_space)))
        assert matrix_residual < 1e-11
    chern = plaquette_chern(vectors[..., 0])
    rows = np.sum(abs(real_space), axis=(0,1,3))
    root = int(rows.argmax())
    distances = np.minimum(np.arange(length), (-np.arange(length)) % length)
    radii = np.maximum(distances[:,None], distances[None,:])
    local_witnesses = {}
    for radius in (0,1,2,3):
        candidate = np.where((radii<=radius)[...,None],abs(real_space[:,:,root,:]),0.)
        local_witnesses[radius] = float(candidate.sum())
    signed_entries = []
    for dx, dy, orbital in np.ndindex(length,length,2):
        number = float(real_space[dx,dy,root,orbital])
        if abs(number)>1e-12 and radii[dx,dy]<=3:
            signed_entries.append((abs(number), int(dx if dx<=length//2 else dx-length), int(dy if dy<=length//2 else dy-length),int(orbital),float(np.sign(number))))
    signed_entries.sort(reverse=True)
    candidates = []
    running=0.
    for count, entry in enumerate(signed_entries,1):
        running += entry[0]
        if count < 2 or running <= 1:
            continue
        entries = signed_entries[:count]
        radius = max(max(abs(value[1]),abs(value[2])) for value in entries)
        target = .5 * (1+running/count)
        free = .5 * (1+1/count)
        divergence = float(rel_entr(target,free) + rel_entr(1-target,1-free))
        candidates.append(dict(terms=count, radius=radius, witness_sum=running,
                               relative_entropy_density_lower_nats_per_cell=divergence/(2*radius+1)**2,
                               star=[[value[1],value[2],value[3],value[4]] for value in entries]))
    best = max(candidates,key=lambda item:item['relative_entropy_density_lower_nats_per_cell']) if candidates else None
    gap = float(np.min(abs(eigenvalues)))
    minimum_purity = float(np.min(abs(purity)))
    if abs(chern)>0.5 and length>=12:
        assert max(rows) + 1e-10 >= np.sqrt(2)*minimum_purity
    return dict(kind=kind,mass=mass,length=length,beta=beta,chern=chern,single_particle_gap=gap,
                min_singular_covariance=minimum_purity,max_absolute_row_sum=float(max(rows)),
                local_witnesses=local_witnesses,best_local_star=best,direct_matrix_residual=matrix_residual if direct else None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=('smoke','full'))
    mode = parser.parse_args().mode
    if mode=='smoke':
        checks = [properties('chiral',-1,2,2.,True),properties('weak_dimer',0.,2,2.,True),
                  properties('chiral',-1,16,2.),properties('weak_dimer',0.,16,2.)]
    else:
        checks = [properties(kind,mass,length,beta) for kind,mass in [('chiral',-1),('chiral',1),('chiral',-3),('atomic',0),('weak_dimer',0)]
                  for length in (24,48,96) for beta in (None,2.,1.,.4)]
    for item in checks:
        if item['length'] < 12:
            continue
        topological = item['kind']=='chiral' and abs(item['mass'])<2
        assert abs(abs(item['chern'])-int(topological))<1e-10
        if item['kind'] in ('atomic','weak_dimer'):
            assert abs(item['max_absolute_row_sum']-item['min_singular_covariance'])<1e-11
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/f'{mode}.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    print('mode',mode,'cases',len(checks))
    print([ {key:item[key] for key in ('kind','length','mass','beta','chern','max_absolute_row_sum','direct_matrix_residual')}
           for item in checks if mode=='smoke' or (item['length']==96 and item['beta']==2.)])


if __name__=='__main__':
    main()
