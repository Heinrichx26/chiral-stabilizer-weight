import argparse
import json
import math
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np
from mpmath import iv


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results' / 'energy'
SCALE = 10**12
SPECTRAL_SCALE = 4096
BETA_TENTHS = tuple(range(51))


def grid_strip(arguments):
    mesh, start, stop, temperatures = arguments
    iv.dps = 30
    directions = [1 - iv.cos(iv.pi * (2 * index + 1) / mesh) for index in range(mesh // 2)]
    sums = [iv.mpf(0) for beta in temperatures]
    moments = [iv.mpf(0) for beta in temperatures]
    spectrum = Counter()
    for first in range(start, stop):
        for second in range(first + 1):
            energy = iv.sqrt(1 + 2 * directions[first] * directions[second])
            mass = 1 - directions[first] - directions[second]
            weight = 1 if first == second else 2
            upper_bin = min(3 * SPECTRAL_SCALE, int((energy * SPECTRAL_SCALE).b) + 1)
            spectrum[upper_bin] += weight
            unit = iv.exp(-energy / 10)
            for index, beta in enumerate(temperatures):
                boltzmann = unit ** beta
                factor = weight * ((1 - boltzmann) / (1 + boltzmann))
                sums[index] += factor * energy
                moments[index] += factor * mass / energy
    def endpoints(values):
        return [(int((total * SCALE).a) - 1, int((total * SCALE).b) + 1) for total in values]
    return endpoints(sums), endpoints(moments), spectrum


def numerical_crosscheck(mesh, beta):
    cosine_loss = 1 - np.cos(np.pi * (2 * np.arange(mesh) + 1) / mesh)
    energy = np.sqrt(1 + 2 * np.outer(cosine_loss, cosine_loss))
    return float(-np.mean(energy * np.tanh(beta * energy / 2)))


def main(mode):
    mesh = 32 if mode == 'smoke' else 1024
    if mode == 'full':
        smoke = json.loads((OUTPUT / 'thermal_cert_smoke.json').read_text(encoding='utf-8'))
        assert smoke['passed'] and smoke['mesh'] == 32 and len(smoke['rows']) == len(BETA_TENTHS)
    workers = 1 if mode == 'smoke' else min(8, os.cpu_count() or 1)
    width = max(4, mesh // (8 * workers))
    jobs = [(mesh, start, min(start + width, mesh // 2), BETA_TENTHS)
            for start in range(0, mesh // 2, width)]
    if workers == 1:
        parts = list(map(grid_strip, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(grid_strip, jobs))
    remainder = Fraction(8, 3) * Fraction(355, 113) ** 2 / mesh ** 2
    moment_remainder = 4 * remainder
    rows = []
    for index, beta in enumerate(BETA_TENTHS):
        denominator = SCALE * (mesh // 2) ** 2
        low = -Fraction(sum(part[0][index][1] for part in parts), denominator)
        high = -Fraction(sum(part[0][index][0] for part in parts), denominator)
        crosscheck = numerical_crosscheck(mesh, beta / 10)
        assert float(low) - 2e-14 <= crosscheck <= float(high) + 2e-14
        lower = math.floor((low - remainder) * 10**9)
        upper = math.ceil((high + remainder) * 10**9)
        moment_low = Fraction(sum(part[1][index][0] for part in parts), denominator) - moment_remainder
        moment_high = Fraction(sum(part[1][index][1] for part in parts), denominator) + moment_remainder
        direction = np.cos(np.pi * (2 * np.arange(mesh) + 1) / mesh)
        positive = np.sqrt(1 + 2 * np.outer(1 - direction, 1 - direction))
        reference = np.mean((direction[:, None] + direction - 1) * np.tanh(beta * positive / 20) / positive)
        assert float(moment_low) <= reference <= float(moment_high)
        rows.append(dict(beta_tenths=beta, energy_interval_nano=[lower, upper],
                         magnetization_interval=[str(moment_low), str(moment_high)],
                         midpoint_double=crosscheck))
    assert all(rows[index + 1]['midpoint_double'] < rows[index]['midpoint_double'] for index in range(len(rows) - 1))
    assert rows[10]['energy_interval_nano'][1] < -10**9
    spectrum = sum((strip[2] for strip in parts), Counter())
    assert sum(spectrum.values()) == (mesh // 2)**2
    points = [(Fraction(row['beta_tenths'], 10), Fraction(row['energy_interval_nano'][1], 10**9)) for row in rows]
    hubbard = []
    for beta, width in ((Fraction(1), Fraction(4, 1000)), (Fraction(5), Fraction(2, 5))):
        options = []
        for start, _ in points:
            if start >= beta:
                continue
            segment = [(point, energy) for point, energy in points if start <= point <= beta]
            integral = sum((right-left)*(first+second)/2 for (left,first),(right,second) in zip(segment,segment[1:]))
            secant = integral/(beta-start)
            fraction = (beta-start)/beta
            options.append((2*(-1-secant-width/fraction)/3, fraction, secant))
        lower, fraction, secant = max(options)
        hubbard.append(dict(beta=int(beta), spectral_width=str(width), fraction=str(fraction),
                            secant_upper=str(secant), gate_lower=str(max(Fraction(0),lower))))
    if mode == 'full':
        assert Fraction(hubbard[0]['gate_lower']) > Fraction(3528,100000)
        assert Fraction(hubbard[1]['gate_lower']) > Fraction(1518,100000)
    record = dict(passed=True, mesh=mesh, mode=mode, unit='Delta per two-orbital charged cell',
                  endpoint_unit='1e-9', quadrature_error_max=str(remainder), moment_error_max=str(moment_remainder), rows=rows,
                  spectral_scale=SPECTRAL_SCALE, spectral_bins=sorted(spectrum.items(), reverse=True),
                  stabilizer_energy=-1, norm_upper=3, hubbard=hubbard)
    target = OUTPUT / f'thermal_cert_{mode}.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, indent=2), encoding='utf-8')
    temporary.replace(target)
    print(mode, mesh, 'beta Delta=1', rows[10]['energy_interval_nano'], 'in 1e-9 Delta')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Enclose the charged thermal energy on the continuum torus.')
    parser.add_argument('mode', choices=('smoke', 'full'))
    main(parser.parse_args().mode)
