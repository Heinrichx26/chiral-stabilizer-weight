import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

from centered_hubbard import mode_envelope
from hubbard_cluster import hopping


OUTPUT = Path(__file__).resolve().parents[1] / 'results' / 'energy'


def open_hopping():
    return sum(hopping((2, 2), (first, second)) for first in (0., np.pi)
               for second in (0., np.pi)) / 4


def main(mode):
    if mode == 'full':
        assert json.loads((OUTPUT / 'plaquette_circuit_smoke.json').read_text())['passed']
    one_body = open_hopping()
    kernel = np.block([[one_body.imag, one_body.real], [-one_body.real, one_body.imag]])
    polarization = np.diag([1., -1.] * 4)
    empty = np.zeros_like(polarization)
    initial = np.block([[empty, polarization], [-polarization, empty]])
    rotations = [(2, 1), (3, 0), (6, 5), (7, 4)]
    analytic = 3/(2*math.sqrt(2)) - 1
    optimal_angle = math.atan(.5)
    for angle in (0., np.pi/4, 0.37, optimal_angle):
        transform = np.eye(16)
        for first, second in rotations:
            transform[np.ix_([first, second], [first, second])] = [
                [np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]
        covariance = transform @ initial @ transform.T
        energy = np.sum(kernel * covariance) / 16
        assert abs(energy + np.cos(angle) + .5*np.sin(angle)) < 1e-12
    deficit = Fraction(503026, 10**7)
    table = json.loads((OUTPUT / f'thermal_cert_{mode}.json').read_text())
    floor = mode_envelope(table)(deficit)
    record = dict(mode=mode, passed=True, rotations=rotations, deficit_per_active_cell=analytic,
                  target=float(deficit), spectrum_floor=math.floor(floor*10**7)/10**7,
                  construction_ceiling=math.ceil(float(deficit)/analytic*10**6)/10**6)
    if mode == 'full':
        from hubbard_cluster import sector_basis, sector_matrix

        labels = np.arange(256)
        initial_vector = np.zeros(256, complex)
        initial_vector[0x55] = 1

        def majorana_action(vector, index):
            permutation = labels ^ (1 << index)
            signs = [1-2*(int(label & ((1 << index)-1)).bit_count()%2) for label in labels]
            return vector[permutation]*signs

        vector = initial_vector
        for first, second in rotations:
            action = majorana_action(majorana_action(vector, second), first)
            vector = np.cos(np.pi/8)*vector + np.sin(np.pi/8)*action
        total_energy = 0.
        for particles in range(9):
            states, _, _ = sector_basis(8, particles)
            matrix, _ = sector_matrix(one_body, particles)
            total_energy += float(np.vdot(vector[states], matrix@vector[states]).real)
        assert abs(np.linalg.norm(vector)-1) < 1e-12 and abs(total_energy/4 + 1 + analytic) < 1e-12
        record['statevector_energy_per_cell'] = total_energy/4
    record['arbitrary_angle'] = optimal_angle
    record['arbitrary_rotation_ceiling'] = math.ceil(1e6*float(deficit)/(math.sqrt(5)/2-1))/1e6
    (OUTPUT / f'plaquette_circuit_{mode}.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(mode, record)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Check the four-rotation state against its bulk energy target.')
    parser.add_argument('mode', choices=('smoke', 'full'))
    main(parser.parse_args().mode)
