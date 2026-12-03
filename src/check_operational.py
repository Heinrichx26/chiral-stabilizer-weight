import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from matching_energy import optimal_matching, symplectic


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results' / 'energy'
PAULI_X = np.array([[0, 1], [1, 0]], dtype=complex)
PAULI_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
PAULI_Z = np.diag([1., -1.])


def gaussian_wick(operators, covariance):
    if not operators:
        return 1.0 + 0.0j
    first_type, first_index = operators[0]
    value = 0.0 + 0.0j
    for partner in range(1, len(operators)):
        partner_type, partner_index = operators[partner]
        if first_type == partner_type:
            continue
        if first_type == 'create':
            contraction = covariance[first_index, partner_index]
        else:
            contraction = ((first_index == partner_index)
                           - covariance[partner_index, first_index])
        remainder = operators[1:partner] + operators[partner + 1:]
        value += (-1)**(partner - 1) * contraction * gaussian_wick(remainder, covariance)
    return value


def charged_checks(side, twists, symmetric_grid=False):
    site_count = side**2
    modes = 2 * site_count
    charged = np.kron(np.eye(site_count), -PAULI_Z).astype(complex)
    for row, column in itertools.product(range(side), repeat=2):
        start = 2 * (row * side + column)
        for horizontal, matrix, twist in ((True, PAULI_X, twists[0]), (False, PAULI_Y, twists[1])):
            next_row, next_col = row + int(horizontal), column + int(not horizontal)
            end = 2 * ((next_row % side) * side + next_col % side)
            crosses_boundary = next_row == side if horizontal else next_col == side
            phase = np.exp(1j * twist * crosses_boundary)
            hop = phase * (PAULI_Z - 1j * matrix) / 2
            charged[start:start + 2, end:end + 2] += hop
            charged[end:end + 2, start:start + 2] += hop.conj().T
    grouped_kernel = np.block([[charged.imag, charged.real], [-charged.real, charged.imag]])
    majorana_order = [index for mode in range(modes) for index in (mode, modes + mode)]
    kernel = grouped_kernel[np.ix_(majorana_order, majorana_order)]
    stab = optimal_matching(kernel)
    assert abs(stab / site_count + 1) < 1e-12
    levels = np.linalg.eigvalsh(charged)
    target = sum(levels / (1 + np.exp(levels)))
    momenta = 2 * np.pi * np.arange(side) / side
    kx, ky = np.meshgrid((momenta + twists[0] / side) % (2 * np.pi),
                         (momenta + twists[1] / side) % (2 * np.pi), indexing='ij')
    cosine_x, cosine_y = np.cos(kx), np.cos(ky)
    dispersion = np.sqrt(1 + 2 * (1 - cosine_x) * (1 - cosine_y))
    band_levels = np.sort(np.concatenate((-dispersion.ravel(), dispersion.ravel())))
    band_residual = float(np.max(np.abs(np.sort(levels) - band_levels)))
    thermal_weight = np.tanh(dispersion / 2) / dispersion
    mass_moment = float(np.mean((cosine_x + cosine_y - 1) * thermal_weight))
    sine_moment = float(np.mean(((1 - cosine_x**2) + (1 - cosine_y**2)) / 2 * thermal_weight))
    cosine_moment = float(np.mean(cosine_x * (cosine_x + cosine_y - 1) * thermal_weight))
    moment_amplitude = ((sine_moment + cosine_moment)
                        * (1 + (sine_moment - cosine_moment)**2)
                        + (sine_moment - cosine_moment) * mass_moment**2)
    assert band_residual < 1e-12
    states = np.arange(2**modes)
    operators = []
    for mode in range(modes):
        operator = np.zeros((len(states), len(states)), dtype=complex)
        columns = states[states & (1 << mode) != 0]
        operator[columns ^ (1 << mode), columns] = [(-1)**(int(column) & ((1 << mode)-1)).bit_count() for column in columns]
        operators.append(operator)
    bare = np.zeros((len(states), len(states)), dtype=complex)
    for first, second in zip(*np.nonzero(charged)):
        bare += charged[first, second] * (operators[first].conj().T @ operators[second])
    bare -= np.trace(charged).real / 2 * np.eye(len(states))
    majoranas = []
    for operator in operators:
        creation = operator.conj().T
        majoranas.extend((operator + creation, -1j * (operator - creation)))
    majorana_hamiltonian = sum(
        (1j / 2) * kernel[first, second] * (majoranas[first] @ majoranas[second])
        for first, second in itertools.combinations(range(2 * modes), 2)
    )
    fock_residual = float(np.max(np.abs(majorana_hamiltonian - bare)))
    assert fock_residual < 1e-12
    spectrum, frame = np.linalg.eigh(bare)
    probabilities = np.exp(-(spectrum - spectrum[0]))
    gibbs = (frame * (probabilities / probabilities.sum())) @ frame.conj().T
    baseline = np.dot(spectrum, probabilities / probabilities.sum())
    charged_levels, charged_frame = np.linalg.eigh(charged)
    occupations_in_modes = 1 / (1 + np.exp(charged_levels))
    covariance = (charged_frame * occupations_in_modes) @ charged_frame.conj().T
    covariance = covariance.T
    assert abs(baseline - target) < 2e-12
    occupations = ((states[:, None] >> np.arange(modes)) & 1).astype(float)
    double_occupations = (occupations[:, ::2] * occupations[:, 1::2]).sum(axis=1)
    pi_phase = (-1)**double_occupations
    conjugated = pi_phase[:,None] * bare * pi_phase[None,:]
    amplitude = (np.einsum('ij,ji->', gibbs, conjugated).real - baseline)/(2*site_count)
    wick_pi_energy = 0.0 + 0.0j
    for first, second in zip(*np.nonzero(charged)):
        if first // 2 == second // 2:
            wick_pi_energy += charged[first, second] * covariance[first, second]
            continue
        first_spectator = first ^ 1
        second_spectator = second ^ 1
        base = [('create', first), ('annihilate', second)]
        for insertions, factor in (((), 1), ((first_spectator,), -2),
                                   ((second_spectator,), -2),
                                   ((first_spectator, second_spectator), 4)):
            sequence = base + [operator for spectator in insertions
                               for operator in (('create', spectator), ('annihilate', spectator))]
            wick_pi_energy += factor * charged[first, second] * gaussian_wick(sequence, covariance)
    wick_amplitude = float((wick_pi_energy.real - baseline) / (2 * site_count))
    wick_residual = float(abs(wick_amplitude - amplitude))
    assert wick_residual < 1e-12
    if symmetric_grid:
        assert abs(moment_amplitude - amplitude) < 2e-12, (moment_amplitude, amplitude)
    energy_checks = []
    for angle in (0., .2, -.2, .41, np.pi/2, np.pi):
        unitary = np.exp(1j * angle * double_occupations)
        dressed_state = unitary[:, None] * gibbs * unitary.conj()[None, :]
        observed = np.einsum('ij,ji->', dressed_state, bare).real
        rise = (observed - baseline) / site_count
        conjugate_rise = (np.einsum('ij,ji->', dressed_state, conjugated).real-baseline)/site_count
        assert abs(rise-amplitude*(1-np.cos(angle))) < 1e-12
        assert abs(conjugate_rise-amplitude*(1+np.cos(angle))) < 1e-12
        assert -1e-12 <= rise <= 2 * (1 - np.cos(angle)) + 1e-12
        pairs = occupations.T @ (np.diag(dressed_state).real[:, None] * occupations)
        residuals = []
        for first, second in itertools.combinations(range(modes), 2):
            correlator = np.einsum('ij,ji->', dressed_state, operators[first].conj().T @ operators[second])
            residuals.append(abs(pairs[first, second] - pairs[first, first]*pairs[second, second] + abs(correlator)**2))
        wick = max(residuals)
        assert wick < 1e-12 if angle == 0 else wick > 1e-7
        energy_checks.append(dict(angle=angle, increase_per_cell=rise, conjugate_increase_per_cell=conjugate_rise,
                                  max_density_wick_residual=wick))
    assert abs(energy_checks[1]['increase_per_cell'] - energy_checks[2]['increase_per_cell']) < 1e-12
    interaction = .004 * np.diag(double_occupations)
    interacting_levels, eigenvectors = np.linalg.eigh(bare + interaction)
    weights = np.exp(-(interacting_levels - interacting_levels[0]))
    density = (eigenvectors * (weights / weights.sum())) @ eigenvectors.conj().T
    hubbard = np.einsum('ij,ji->', density, bare).real / site_count
    relaxed = np.sum(levels / (1 + np.exp(.9 * levels))) / site_count + .04
    assert hubbard <= relaxed + 1e-11
    inverse_temp, fraction = 5., .82
    bare_weights = np.exp(-inverse_temp * spectrum - logsumexp(-inverse_temp * spectrum))
    double_in_free = float(np.dot(double_occupations, abs(frame) ** 2 @ bare_weights) / site_count)
    one_body_density = (charged_frame * (1 / (1 + np.exp(inverse_temp * charged_levels)))) @ charged_frame.conj().T
    wick_double = float(np.mean([np.linalg.det(one_body_density[start:start+2, start:start+2]).real
                                 for start in range(0, modes, 2)]))
    assert abs(double_in_free - wick_double) < 1e-12
    secant = ((logsumexp(-(1 - fraction) * inverse_temp * spectrum) - logsumexp(-inverse_temp * spectrum))
              / (fraction * inverse_temp * site_count))
    hubbard_rows = []
    for coupling in (-.4, .4, 2.):
        perturbed, basis = np.linalg.eigh(bare + coupling * np.diag(double_occupations))
        weights = np.exp(-inverse_temp * perturbed - logsumexp(-inverse_temp * perturbed))
        observed = float(np.dot(weights, np.diag(basis.conj().T @ bare @ basis).real) / site_count)
        upper = secant + (coupling * double_in_free - min(coupling, 0.)) / fraction
        assert observed <= upper + 1e-12
        hubbard_rows.append(dict(coupling=coupling, measured_quadratic_energy=observed, upper_energy=float(upper)))
    many_body_residual = float(np.max(np.abs(np.sort(occupations @ levels) - spectrum)))
    assert many_body_residual < 2e-12
    return dict(twists=twists, modes=modes, cell_count=site_count, matching_per_cell=stab/site_count,
                fock_to_band_residual=float(abs(baseline-target)), band_dispersion_residual=band_residual,
                many_body_spectrum_residual=many_body_residual,
                symmetric_moment_residual=float(abs(moment_amplitude-amplitude)) if symmetric_grid else None,
                majorana_operator_residual=fock_residual, gaussian_wick_amplitude=wick_amplitude,
                gaussian_wick_residual=wick_residual, dual_witness_amplitude=amplitude,
                dressed=energy_checks,
                hubbard_energy_per_cell=hubbard, variational_upper_per_cell=relaxed,
                hubbard_cold=dict(beta=inverse_temp, double_occupancy=double_in_free,
                                  wick_residual=abs(double_in_free-wick_double), cases=hubbard_rows))


def chern_check(mesh):
    momenta = 2 * np.pi * np.arange(mesh) / mesh
    particle = np.empty((mesh, mesh, 2, 1), complex)
    doubled = np.empty((mesh, mesh, 4, 2), complex)
    for first, second in itertools.product(range(mesh), repeat=2):
        horizontal, vertical = momenta[first], momenta[second]
        mass = np.cos(horizontal) + np.cos(vertical) - 1
        kinetic = np.sin(horizontal)*PAULI_X + np.sin(vertical)*PAULI_Y
        electron = mass * PAULI_Z + kinetic
        hole = -(mass * PAULI_Z - kinetic).T
        particle[first, second] = np.linalg.eigh(electron)[1][:, :1]
        zeros = np.zeros((2, 2), complex)
        doubled[first, second] = np.linalg.eigh(np.block([[electron, zeros], [zeros, hole]]))[1][:, :2]
    def flux(frame):
        links = []
        for axis in (0, 1):
            overlaps = frame.conj().swapaxes(-1, -2) @ np.roll(frame, -1, axis=axis)
            factors = np.linalg.det(overlaps)
            assert np.min(abs(factors)) > .5
            links.append(factors / abs(factors))
        horizontal, vertical = links
        loops = horizontal * np.roll(vertical, -1, axis=0) / (np.roll(horizontal, -1, axis=1) * vertical)
        return float(np.angle(loops).sum() / (2 * np.pi))
    charge_chern, majorana_chern = flux(particle), flux(doubled)
    assert abs(abs(charge_chern) - 1) < 1e-12 and abs(majorana_chern - 2 * charge_chern) < 1e-12
    return dict(mesh=mesh, charge=charge_chern, doubled=majorana_chern)


def gate_check(modes):
    bits = np.arange(2**modes)
    matrices = []
    for mask in range(4**modes):
        xmask, zmask = mask % (2**modes), mask >> modes
        matrix = np.zeros((len(bits), len(bits)), complex)
        matrix[bits ^ xmask, bits] = [(1j)**(xmask & zmask).bit_count() * (-1)**(int(state) & zmask).bit_count() for state in bits]
        matrices.append(matrix)
    labels = []
    for site in range(modes):
        prefix = (1 << site) - 1
        labels.extend([(1 << site) | (prefix << modes), (1 << site) | ((prefix | (1 << site)) << modes)])
    bilinears = [1j * matrices[first] @ matrices[second] for first, second in itertools.combinations(labels, 2)]
    generator = np.random.default_rng(22069 + modes)
    upper = np.triu_indices(2*modes, 1)
    pairs = []
    for trial in range(2 if modes == 2 else 6):
        kernel = np.zeros((2*modes, 2*modes))
        kernel[upper] = generator.normal(size=len(upper[0]))
        kernel -= kernel.T.copy()
        band_energies = np.linalg.eigvalsh(1j * kernel)[modes:][::-1]
        pairs.append((sum(weight * term / 2 for weight, term in zip(kernel[upper], bilinears)),
                      optimal_matching(kernel), np.r_[0., np.cumsum(band_energies)]))
    groups = {frozenset([0]): ()}
    tested = 0
    max_error = 0.
    largest_one_logical = 0.
    for rank in range(modes + 1):
        descendants = {}
        for span, basis in groups.items():
            classes = {}
            for label in labels:
                key = tuple(symplectic(label, term, modes) for term in basis)
                classes[key] = classes.get(key, 0) + 1
            required = sum((size - 1)//2 for size in classes.values())
            assert required <= modes - rank
            for signs in itertools.product((-1, 1), repeat=rank):
                projector = matrices[0]
                for sign, term in zip(signs, basis):
                    projector = projector @ ((matrices[0] + sign * matrices[term])/2)
                eigenvalues, eigenvectors = np.linalg.eigh(projector)
                frame = eigenvectors[:, eigenvalues > .5]
                assert frame.shape[1] == 2**(modes-rank)
                for hamiltonian, threshold, partial_sums in pairs:
                    minimum = np.linalg.eigvalsh(frame.conj().T @ hamiltonian @ frame)[0]
                    bandwidth = partial_sums[1]
                    ratio = (threshold - minimum) / bandwidth
                    if rank == modes - 1:
                        largest_one_logical = max(largest_one_logical, ratio)
                    max_error = max(max_error, (2*(threshold-minimum)-partial_sums[modes-rank])/bandwidth)
                    tested += 1
            if rank < modes:
                for term in range(1, 4**modes):
                    if term not in span and all(symplectic(term, prior, modes) == 0 for prior in basis):
                        extended = span.union(value ^ term for value in span)
                        descendants.setdefault(extended, basis + (term,))
        groups = descendants
    assert max_error < 2e-12 and largest_one_logical > .01
    return dict(modes=modes, compressed_spectra=tested, largest_violation=max_error,
                largest_margin_in_bandwidth_units_for_one_logical=largest_one_logical)


def main(mode):
    if mode == 'full':
        assert json.loads((OUTPUT/'operational_smoke.json').read_text(encoding='utf-8'))['passed']
    with threadpool_limits(limits=1):
        record = dict(passed=True, mode=mode, finite_energy=charged_checks(2, (.39,-.61)),
                      reflection_symmetric_torus=charged_checks(2, (np.pi,np.pi), symmetric_grid=True),
                      topology=chern_check(12 if mode == 'smoke' else 40),
                      gate_witness=gate_check(2 if mode == 'smoke' else 3))
    (OUTPUT/f'operational_{mode}.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(mode, record['topology'], record['gate_witness'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Check the energy-to-gate inequality and charged examples independently.')
    parser.add_argument('mode', choices=('smoke', 'full'))
    main(parser.parse_args().mode)
