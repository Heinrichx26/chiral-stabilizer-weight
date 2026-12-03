import argparse
import json
from pathlib import Path

import numpy as np

from projector_bands import fields


RESULTS = Path(__file__).resolve().parents[1] / 'results' / 'energy'


def line_chern(frame):
    horizontal = np.sum(frame.conj() * np.roll(frame, -1, axis=0), axis=-1)
    vertical = np.sum(frame.conj() * np.roll(frame, -1, axis=1), axis=-1)
    links = horizontal * np.roll(vertical, -1, axis=0) * np.roll(horizontal, -1, axis=1).conj() * vertical.conj()
    assert np.min(abs(links)) > 1e-7
    return float(np.mean(np.angle(links)) * links.size / (2*np.pi))


def main(mode):
    if mode == 'full':
        assert json.loads((RESULTS / 'twist_energy_smoke.json').read_text())['passed']
    side = 12 if mode == 'smoke' else 48
    angles = 2*np.pi*np.arange(side)/side
    vector, _, _ = fields('square', side, np.sin(angles), np.cos(angles))
    normal = vector / np.linalg.norm(vector, axis=0)
    paulis = np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]])
    projector = (np.eye(2)-np.einsum('mxy,mab->xyab',normal,paulis))/2
    complement = np.eye(2)-projector
    identity_density = np.array([[1.,0.],[0.,0.]])
    reference = line_chern(np.linalg.eigh(projector)[1][..., -1])
    assert abs(abs(reference)-1) < 1e-10
    cases = []
    for mixture in (.51,.67,.9):
        state = mixture * projector + (1-mixture)*identity_density
        values, basis = np.linalg.eigh(state)
        leading = basis[..., -1]
        excess = np.einsum('xyab,xyba->xy',state,complement).real
        overlap = np.einsum('xya,xyab,xyb->xy',leading.conj(),projector,leading).real
        assert np.all(values[..., 1]-values[..., 0] >= 1-2*excess-1e-12)
        assert excess.max() < .5 and overlap.min() > 0
        observed = line_chern(leading)
        assert abs(observed-reference)<1e-10
        cases.append(dict(ground_weight=mixture, max_energy_over_gap=float(excess.max()),
                          min_purity_gap=float(np.min(values[...,1]-values[...,0])), chern=observed))
    threshold = .5*np.eye(2)
    assert np.allclose(np.einsum('ab,xyba->xy',threshold,complement), .5)
    assert np.ptp(np.linalg.eigvalsh(threshold)) == 0
    assert abs(np.einsum('ab,xyba->xy',identity_density,complement).real.max()-1) < 1e-12
    record = dict(mode=mode, passed=True, mesh=side, reference_chern=reference, mixtures=cases,
                  equal_mixture_excitation=.5, equal_mixture_purity_gap=0., constant_pure_max_excitation=1.)
    (RESULTS / f'twist_energy_{mode}.json').write_text(json.dumps(record, indent=2),encoding='utf8')
    print(mode, 'twist Chern and half-gap tests',record['reference_chern'],len(cases))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Check energy criteria for the leading line of a mixed-state family.')
    parser.add_argument('mode', choices=('smoke','full'))
    main(parser.parse_args().mode)
