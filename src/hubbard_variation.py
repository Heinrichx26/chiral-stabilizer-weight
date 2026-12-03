import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
from mpmath import iv
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

from centered_hubbard import certified_margin, interval_inputs, mode_envelope, temperature_samples
from hubbard_cluster import hopping, sector_matrix


OUTPUT = Path(__file__).resolve().parents[1] / 'results' / 'energy'
BIN = 512
PAD = 1e-8
MASSES = (.5, .75, 1., 1.25, 1.5, 1.625, 1.75, 1.875, 2.125, 2.25, 2.5, 3.)
BETAS = (1., 1.5, 2., 3., 5., 8., 0.)


def thermal_tables():
    iv.dps = 30
    energies = [iv.mpf(index) / BIN for index in range(5 * BIN + 3)]
    tables = []
    for beta in BETAS:
        if beta == 0:
            tables.append((np.ones(len(energies)), np.ones(len(energies)), np.zeros(len(energies))))
            continue
        factors = [iv.exp(-beta * energy) for energy in energies]
        occupations = [(1 - factor) / (1 + factor) for factor in factors]
        entropies = [2 * (iv.log(1 + factor) + beta * energy * factor / (1 + factor)) for energy, factor in zip(energies, factors)]
        tables.append((np.array([float(entry.a) for entry in occupations]) - 2e-15,
                       np.array([float(entry.b) for entry in occupations]) + 2e-15,
                       np.array([float(entry.a) for entry in entropies]) - 3e-15))
    return tables


def trial_states(side, tables):
    iv.dps = 30
    cosine = np.array([float(iv.cos(2 * iv.pi * index / side).mid) for index in range(side)])
    total = cosine[:, None] + cosine
    product = cosine[:, None] * cosine
    trial = []
    for mass in MASSES:
        energies = np.sqrt(2 + 2 * product - 2 * mass * total + mass**2)
        assert energies.min() >= .125 - 1e-12
        low = np.floor((energies - 1e-11) * BIN).astype(int)
        high = np.ceil((energies + 1e-11) * BIN).astype(int)
        direction = (mass - total) / energies
        for beta, (factor_low, factor_high, entropy_low) in zip(BETAS, tables):
            first, second = direction * factor_low[low], direction * factor_high[high]
            pol_low = float(np.minimum(first, second).mean()) - PAD
            pol_high = float(np.maximum(first, second).mean()) + PAD
            block = -float(np.mean((energies - 1e-11) * factor_low[low])) + max((mass-1)*pol_low, (mass-1)*pol_high) + PAD
            kinetic = (1 - 1/side) * block - pol_low/side + PAD
            trial.append(dict(mass=mass, beta=beta or None, kinetic=kinetic, polarization=[pol_low, pol_high],
                              entropy=max(0., float(entropy_low[high].mean()) - PAD)))
    return trial


def cluster_spectra(couplings, fractions):
    onsite = np.diag([-1, 1] * 4)
    open_band = sum(hopping((2, 2), (horizontal, vertical)) for horizontal in (0., np.pi) for vertical in (0., np.pi)) / 4
    bare = 2 * open_band - onsite
    sectors = [sector_matrix(bare, number) for number in range(9)]
    spectra = np.empty((len(couplings), len(fractions), 256))
    largest_defect = 0.
    with threadpool_limits(limits=1):
        for index, coupling in enumerate(couplings):
            for place, fraction in enumerate(fractions):
                levels = []
                for kinetic, interaction in sectors:
                    matrix = (1-fraction) * kinetic + coupling * np.diag(interaction)
                    values, basis = eigh(matrix, check_finite=False, driver='evd')
                    residual = np.linalg.norm(matrix @ basis - basis * values, 'fro')
                    defect = np.linalg.norm(basis.conj().T @ basis - np.eye(len(values)), 'fro')
                    largest_defect = max(largest_defect, residual + 64 * defect)
                    levels.extend(values)
                spectra[index, place] = levels
    assert largest_defect < 1e-9
    return spectra - 1e-7, largest_defect


def free_lower(spectra, temperature):
    if temperature == 0:
        return spectra.min(axis=-1) / 4 - PAD
    minimum = spectra.min(axis=-1, keepdims=True)
    arguments = np.clip((spectra-minimum)/temperature-1e-11, 0, 40)
    integers = arguments.astype(int)
    remainder = arguments-integers
    polynomial = np.ones_like(arguments)
    for degree in range(14, 0, -1):
        polynomial = 1-remainder*polynomial/degree
    weights = np.array([float(iv.exp(-iv.mpf(index)).b)+1e-15 for index in range(41)])
    partition_upper = np.sum((polynomial+1e-13)*weights[integers], axis=-1) + 1e-10
    mantissas, powers = np.frexp(partition_upper)
    ratio = (2*mantissas-1)/(2*mantissas+1)
    series = sum(ratio**degree/degree for degree in range(1, 30, 2))
    log_upper = (powers-1)*float(iv.log(2).b) + 2*series + 1e-12
    return minimum[...,0]/4-temperature*log_upper/4-PAD


def free_upper(trials, couplings, temperature):
    pol = np.array([entry['polarization'] for entry in trials])
    square_low = np.where(pol.prod(axis=1) <= 0, 0., np.min(pol**2, axis=1))
    square_high = np.max(pol**2, axis=1)
    return (np.array([entry['kinetic'] - temperature * entry['entropy'] for entry in trials])[None, :]
            - np.minimum(couplings[:, None] * square_low, couplings[:, None] * square_high)/4 + PAD)


def legacy_curve(couplings, beta):
    angles = 2*np.pi*(np.arange(192)+.5)/192
    cosine = np.cos(angles)
    mass = 1-cosine[:, None]-cosine
    energy = np.sqrt(1+2*np.outer(1-cosine, 1-cosine))
    pol = np.mean(mass/energy * np.tanh(beta*energy/2))
    fractions = np.arange(1, 101)/100
    reference = np.logaddexp(0., -beta * energy).mean()
    chord = np.array([-energy.mean()+2*(np.logaddexp(0., -(1-part)*beta*energy).mean()-reference)/(part*beta) for part in fractions])
    values = np.min(chord[None, :] + (abs(couplings)-couplings*pol**2)[:, None]/(4*fractions), axis=1)
    values[couplings == 0] = -np.mean(energy*np.tanh(beta*energy/2))
    return values


def main(mode):
    small = mode == 'smoke'
    if not small:
        assert json.loads((OUTPUT / 'hubbard_variation_smoke.json').read_text())['passed']
    side = 32 if small else 512
    couplings = np.arange(-3.5, 4.001, .5 if small else .125)
    fractions = np.arange(1, 11 if small else 21) / (10 if small else 20)
    temperatures = np.arange((10 if small else 60)+1) / (8 if small else 48)
    trials = trial_states(side, thermal_tables())
    spectra, residual = cluster_spectra(couplings, fractions)
    free_record = json.loads((OUTPUT / f'thermal_cert_{mode}.json').read_text())
    inverse = mode_envelope(free_record)
    free_inputs = interval_inputs(Fraction(5), Fraction(5), *temperature_samples(free_record))
    projector = json.loads((OUTPUT / f'projector_bands_{mode}.json').read_text())['models'][0]
    cost_ceiling = min(projector['cost_interval'][1], json.loads((OUTPUT / f'band_mass_{mode}.json').read_text())['mass_one_cost_micro'][1]/1e6)
    flat_floor = projector['flat_floor']
    previous = json.loads((OUTPUT / f'thermal_extension_{mode}.json').read_text())
    old_t, old_u = np.array(previous['temp_edges']), np.array(previous['u_edges'])
    old_map = np.array(previous['cells']) / previous['scale']
    def gate_count(upper):
        margin = max(0, math.floor((-1 - upper)*1e7))
        spectral = math.floor(inverse(Fraction(margin, 10**7))*1e6)/1e6
        flattened = max(0., math.floor(2e6*(flat_floor - cost_ceiling + margin/1e7 - 1e-10))/1e6)
        return spectral, max(spectral, flattened)
    floor_map = []
    for cold, warm in zip(temperatures, temperatures[1:]):
        trial = free_upper(trials, couplings, cold)
        bound = free_lower(spectra, warm)
        upper = np.maximum(trial[:-1], trial[1:]).min(axis=1)
        lower = np.minimum(bound[:-1], bound[1:])
        patch = np.min((upper[:, None]-lower)/fractions+PAD, axis=1)
        counts = [gate_count(entry)[1] for entry in patch]
        temp_mask = (old_t[:-1] < warm) & (old_t[1:] > cold)
        for col,(left,right) in enumerate(zip(couplings,couplings[1:])):
            if old_u[0] <= left and right <= old_u[-1]:
                u_mask = (old_u[:-1] < right) & (old_u[1:] > left)
                counts[col] = max(counts[col], float(old_map[np.ix_(temp_mask, u_mask)].min()))
        floor_map.append(counts)
    cases = []
    old_curve = legacy_curve(couplings, 5.)
    for temperature in (0., .2):
        trials_all = free_upper(trials, couplings, temperature)
        bound = free_lower(spectra, temperature)
        free_indices = [index for index, trial in enumerate(trials) if trial['mass']==1.]
        for index, coupling in enumerate(couplings):
            selected = int(trials_all[index].argmin())
            estimates = (trials_all[index,selected]-bound[index])/fractions + PAD
            best = int(estimates.argmin())
            upper = float(estimates[best])
            spectral, combined = gate_count(upper)
            previous_upper = None
            if temperature == .2:
                value = Fraction(str(coupling))
                free_margin = certified_margin(free_inputs, value, value)
                if free_margin > 0:
                    previous_upper = float(-1-free_margin) + 1e-12
            cases.append(dict(temperature=temperature, coupling=coupling, upper=upper, count=combined, spectral_count=spectral,
                              mass=trials[selected]['mass'], trial_beta=trials[selected]['beta'], fraction=float(fractions[best]),
                              mass_one_upper=float(np.min((trials_all[index,free_indices].min()-bound[index])/fractions)+PAD),
                              original_secant=float(old_curve[index]) if temperature else None, free_certified_upper=previous_upper))
    def critical(mesh):
        angles = 2*np.pi*(np.arange(mesh)+.5)/mesh
        mass = 2-np.cos(angles[:,None])-np.cos(angles)
        energy = np.sqrt(mass**2+np.sin(angles[:,None])**2+np.sin(angles)**2)
        return float(2/np.mean(mass/energy))
    phase = [critical(mesh) for mesh in ((48,96) if small else (192,384,768))]
    assert abs(phase[-1]-phase[-2]) < 1e-5
    at_two = next(case for case in cases if case['temperature']==.2 and case['coupling']==2)
    assert at_two['upper'] < at_two['mass_one_upper'] < at_two['original_secant'] and at_two['upper'] < -1.15
    record = dict(mode=mode, passed=True, block_side=side, cluster_residual=residual, flat_floor=flat_floor, cost_ceiling=cost_ceiling, trials=trials, fractions=fractions.tolist(),
                  u_edges=couplings.tolist(), temp_edges=temperatures.tolist(), density=floor_map, curves=cases, mass_closure=phase)
    target = OUTPUT / f'hubbard_variation_{mode}.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, separators=(',',':')), encoding='utf8')
    temporary.replace(target)
    print(mode, at_two, 'homogeneous mass closure', phase[-1])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Bound the bulk Hubbard quadratic energy with mass variation and translated plaquettes.')
    parser.add_argument('mode', choices=('smoke', 'full'))
    main(parser.parse_args().mode)
