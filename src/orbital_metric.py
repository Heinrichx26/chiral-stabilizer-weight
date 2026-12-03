import argparse
import json
import math
from pathlib import Path

import numpy as np

from projector_bands import fields


RESULTS = Path(__file__).resolve().parents[1] / 'results' / 'energy'


def check_band(name, mesh):
    angles = 2 * np.pi * np.arange(mesh) / mesh
    field, grad_x, grad_y = fields('honeycomb' if name == 'displaced' else 'square', mesh,
                                   np.sin(angles), np.cos(angles))
    if name == 'chain':
        field[:2] *= .6
        field[2] = 2 * field[2] + 1.5
        for gradient in (grad_x, grad_y):
            gradient[:2] *= .6
            gradient[2] *= 2
    if name == 'displaced':
        vertical = np.array([0., 0., 1.])[:, None, None]
        tangent = np.cross(vertical, field, axis=0)
        grad_x = grad_x + 3 * tangent
        grad_y = grad_y - 2 * tangent
        phase = np.exp(1j * (3 * angles[:, None] - 2 * angles))
        for vector in (field, grad_x, grad_y):
            rotated = (vector[0] + 1j * vector[1]) * phase
            vector[:2] = rotated.real, rotated.imag
    energy = np.linalg.norm(field, axis=0)
    tilt = .12 if name == 'chain' else 0.
    weight = energy - abs(tilt)
    jacobian = np.sum(field * np.cross(grad_x, grad_y, axis=0), axis=0) / energy**3
    degree = np.pi * np.mean(jacobian)
    assert abs(abs(degree) - 1) < 2e-4 and weight.min() > .15
    internal = np.mean(energy - np.maximum(abs(tilt), abs(field[2])))
    equatorial = np.mean(energy - np.hypot(field[0], field[1]))
    sphere_mean = 4 * (1 - 1 / math.sqrt(2)) / 3
    metric_cost = sphere_mean**2 / (np.pi**2 * np.mean(jacobian**2 / weight))
    coefficients = np.fft.fft2(np.stack((tilt + field[2], tilt - field[2], field[0] - 1j*field[1])), axes=(1, 2)) / mesh**2
    strengths = np.maximum(abs(coefficients.real), abs(coefficients.imag))
    strongest = np.max(strengths, axis=(1, 2))
    matching = np.mean(energy) - max(np.mean(strongest[:2]), strongest[2])
    internal_shift = np.unravel_index(np.argmax(strengths[0]), energy.shape)
    branch = ('translated' if strongest[2] > np.mean(strongest[:2]) else
              'internal chain' if any(internal_shift) else 'occupation')
    if name == 'displaced':
        assert strengths[2, 0, 0] < 1e-12
    assert metric_cost <= min(internal, equatorial) + 1e-8 <= matching + 1e-7
    return dict(example=name, branch=branch, degree=float(degree), matching=float(matching),
                orbital_floor=float(min(internal, equatorial)), metric_floor=float(metric_cost))


def main(mode):
    if mode == 'full':
        assert json.loads((RESULTS / 'orbital_metric_smoke.json').read_text())['passed']
    mesh = 64 if mode == 'smoke' else 256
    records = [check_band(name, mesh) for name in ('square', 'displaced', 'chain')]
    assert [row['branch'] for row in records] == ['occupation', 'translated', 'internal chain']
    result = dict(passed=True, mode=mode, mesh=mesh, models=records)
    (RESULTS / f'orbital_metric_{mode}.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(mode, records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test the physical-orbital metric bound on three matching classes.')
    parser.add_argument('mode', choices=('smoke', 'full'))
    main(parser.parse_args().mode)
