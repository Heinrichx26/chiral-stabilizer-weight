import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import networkx as nx

from thermal_natural_noise import frozen_witness


ROOT = Path(__file__).resolve().parents[1]


def main(mode):
    manifest = ROOT / 'SHA256SUMS'
    if manifest.is_file():
        for line in manifest.read_text(encoding='utf-8').splitlines():
            expected, name = line.split('  ', 1)
            assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name

    def read(stem):
        name = f'{stem}_{mode}.json'
        return json.loads((ROOT / 'results' / 'energy' / name).read_text(encoding='utf-8'))

    spectral = read('spectral_weight')
    assert spectral['passed'] and spectral['script_sha256'] == hashlib.sha256((ROOT/'src/spectral_weight.py').read_bytes()).hexdigest()
    assert np.allclose(sorted(spectral['uniform_sector_cherns']),[-1,1],atol=1e-11,rtol=0)
    for check in spectral['finite']:
        assert check['spectral_edges'] > 0 and check['maximum_log_tail_ratio'] <= 2e-11
        assert check['maximum_log_laplace_ratio'] <= 2e-11 and check['maximum_dressing_norm_ratio'] <= 1+1e-11
    control = spectral['real_example']
    fidelity = (1+1/np.sqrt(2))/2
    assert control['states'] == 1080 and control['ground_dimension'] == 2 and control['real_cat_residual'] < 1e-13
    assert np.isclose(control['squared_ground_space_overlap'],fidelity) and fidelity/2-1e-12 <= control['real_fidelity'] <= fidelity+1e-12
    assert len(control['transverse_field']) == 9
    assert all(abs(row['threshold']+1/np.sqrt(2))<1e-11 and row['ground']<=-1+1e-11 for row in control['transverse_field'])
    for row in spectral['binomial_rates']:
        step = row['deficit']/(2*np.sqrt(2))
        divergence = (fidelity+step)*np.log1p(step/fidelity)+(1-fidelity-step)*np.log1p(-step/(1-fidelity))
        assert abs(divergence-row['binomial']) < 2e-15 and row['universal'] == row['deficit']**2/2
    assert all(row['ground_overlap'] <= row['spectral_upper'] and np.isclose(row['ground_overlap'],fidelity**row['size'])
               for row in spectral['product_field'])
    assert all(row['maximum_cut_residual']<1e-10 and row['minimum_wall_margin'] > -1e-10 for row in spectral['conjugate_bands'])
    selection = spectral['dressed_selection']
    probabilities = selection['positive_outcome']
    assert selection['number_of_paulis']>1 and np.allclose(selection['coefficient_norm']*(2*np.array(probabilities)-1),[1,-1])
    assert max(selection['selection_errors'][-1]['positive_miss'],selection['selection_errors'][-1]['negative_false'])<1e-5
    assert all(np.isclose(row['budget'],4*row['side']**2) and np.isclose(row['degree'],4.5) for row in spectral['square_weights'])
    honeycomb = spectral['honeycomb']
    assert np.isclose(honeycomb['asymptotic_rate_floor'], 9/1820)
    assert all(np.isclose(row['weight_upper'],np.exp(-9*row['spins']/1820)) for row in honeycomb['finite_edge'])
    if mode == 'full':
        assert sum(row['spectral_edges'] for row in spectral['finite']) == 236
        assert sum(row['patterns'] for row in spectral['conjugate_bands']) == 578

    pair = read('phase_comparison')
    assert pair['passed'] and pair['script_sha256'] == hashlib.sha256((ROOT/'src/phase_comparison.py').read_bytes()).hexdigest()
    assert pair['shared_gap'] == 1 and pair['shared_directional_norms'] == [1,1] and pair['shared_positive_edges'] == [1,3]
    assert all(np.allclose(row['gap_and_edge'],[1,3]) and np.allclose(row['speeds'],[1,1]) and
               np.isclose(abs(row['chern']),row['sector']=='chern') and row['max_plaquette_flux'] < np.pi for row in pair['bloch'])
    assert max(row['residual'] for row in pair['matching']) < 3e-14
    assert pair['spectral_control']['spectrum_residual'] < 3e-14 and np.isclose(pair['spectral_control']['velocity_at_extremum'],1)
    assert pair['hopping_shifts'] == [[1,0],[0,1]] and pair['electronic_orbitals'] == 2
    assert np.isclose(pair['universal_floor'], 4/(np.pi*(1+np.sqrt(5))**2))
    assert all(np.isclose(row['trivial'],2-2*np.cos(np.deg2rad(row['angle_degrees']))) and
               np.isclose(row['chern'],pair['chern_energy_magnitude']-np.cos(np.deg2rad(row['angle_degrees']))) for row in pair['paths'])
    moments = pair['moments']
    energy_low, energy_high = (Fraction(value,moments['denominator']) for value in moments['energy'])
    polar_low, polar_high = (Fraction(value,moments['denominator']) for value in moments['polarization'])
    assert energy_low < pair['chern_energy_magnitude'] < energy_high and 0 < polar_low < polar_high < 1
    for row in pair['interaction']:
        coupling = Fraction(row['coupling_exact'])
        assert Fraction(row['lower']) == energy_low-1-coupling*(1-polar_low**2)/4
        assert Fraction(row['optimized_lower']) == max([Fraction(row['lower'])]+[
            Fraction(line['intercept'])-coupling*Fraction(line['penalty']) for line in pair['tilted_trials']])
        assert Fraction(row['upper']) == energy_high-1 and row['trivial'] == 0
    assert all(row['finite_gap'] > 1-1e-12 and abs(row['energy']+2+row['coupling']/4)<2e-12
               for row in pair['interacting_checks'] if row['sector']=='trivial')
    if mode=='full':
        assert energy_high-energy_low <= Fraction(1,10**9) and polar_high-polar_low <= Fraction(4,10**9)
        last_lower = Fraction(pair['interaction'][-1]['lower'])
        assert last_lower > Fraction(24474,100000) and 2*last_lower/3 > Fraction(1631,10000)
        assert Fraction(pair['interaction'][-1]['optimized_lower']) > Fraction(308,1000)

    experiment = read('experimental_magic')
    ion = experiment['ion']
    graph = nx.from_edgelist(ion['edges_sorted'])
    assert len(nx.max_weight_matching(graph, maxcardinality=True)) == ion['threshold'] == 10
    groups = list(ion['color_edges'].values())
    assert len(groups) == 3 and all(len(edges) == 9 and nx.is_matching(graph, [tuple(edge) for edge in edges]) for edges in groups)
    assert set(tuple(edge) for edges in groups for edge in edges) == set(map(tuple,ion['edges_sorted']))
    assert max(dict(nx.line_graph(graph).degree()).values()) == ion['anticommutation_weight'] == 4
    assert abs(sum(ion['raw_components'])-ion['observed_sum']) < 1e-12
    independent_limit = sum(ion['raw_components']) - .01 - np.sqrt(486*np.log(160)/300)
    allocation_free = sum(ion['raw_components']) - .01 - np.sqrt(540*np.log(160)/300)
    assert abs(independent_limit-ion['energy_sum_lower']) < 1e-12 and (independent_limit-10)/4 > .12
    assert abs(allocation_free-ion['allocation_free_lower']) < 1e-12 and (allocation_free-10)/4 > .08
    assert np.isclose(ion['gates_lower'], (independent_limit-10)/4)
    assert experiment['superconducting'][0]['excess_per_spin'] > 0 > experiment['superconducting'][1]['excess_per_spin']
    chiral = read('chiral_resources')
    assert chiral['hexagon']['hexagon_charpoly_verified'] and chiral['hexagon']['corner_pair_commutators_checked'] == 66
    assert all(row['conjugation_error'] < 1e-12 for row in chiral['rounding'])
    assert read('hall_dressing')['check']['conjugate_state_fidelity_residual'] < 2e-12
    exchange = read('spin_exchange')
    geometry = exchange['geometry']
    assert geometry['largest_commuting_transverse_star'] == 2 and geometry['every_transverse_term_flips_flux']
    assert len(geometry['product_signs']) == 2 and all(abs(row['transverse']) == geometry['spins'] for row in geometry['product_signs'])
    assert np.isclose(exchange['size_independent_energy_floor'], .9*chiral['zero_flux']['interval_numerators'][0]/10**8-.1)
    assert exchange['gate_energy_coefficient'] == 7 and np.isclose(exchange['exact_stabilizer_energy_per_spin'], -.55)
    mass = read('honeycomb_gap')
    assert mass['script_sha256'] == hashlib.sha256((ROOT/'src/honeycomb_gap.py').read_bytes()).hexdigest()
    assert list(map(Fraction, mass['moments'])) == [Fraction(3,2), Fraction(3,2), Fraction(45,8)]
    assert Fraction(mass['base_floor']) == Fraction(chiral['zero_flux']['interval_numerators'][0], chiral['zero_flux']['denominator'])
    checks = mass['local_spin_checks']
    assert checks['anticommuting_transverse_triples'] == 2 and checks['ring_transverse_terms'] == 12 and sum(checks['corner_spans']) == 8
    comparison = mass['nonzero_exchange_comparison']
    assert Fraction(comparison['true_cost_increase_floor']) > Fraction(58,10000)
    for row in mass['profiles'] + mass['mass'] + [comparison]:
        coupling, corner = Fraction(row['exchange']), Fraction(row['corner'])
        effective = 1 - coupling
        floor = Fraction(row['floor'] if 'floor' in row else row['energy_floor_per_spin'])
        radical = effective + 5*(floor - effective * Fraction(mass['base_floor']) + abs(coupling))
        assert 0 < radical and radical**2 <= effective**2 + 15*corner**2 < (radical + Fraction(1,10**12))**2
        if 'true_cost_increase_floor' in row and Fraction(row['true_cost_increase_floor']) > 0:
            allowance = Fraction(row['increment_floor']) - Fraction(row['true_cost_increase_floor'])
            assert allowance >= 0 and allowance**2 >= 3*coupling**2
    squares = {(row['side'],row['exchange']):row for row in mass['squares']}
    for key, net in [((36,'0'),Fraction(173,1620)), ((96,'1/10'),Fraction(33,2560))]:
        row = squares[key]
        assert Fraction(row['block_floor_per_cell']) - Fraction(row['boundary_penalty_per_cell']) == net == Fraction(row['bulk_floor_per_cell'])
    if mode == 'full':
        assert Fraction(mass['mass'][-1]['gate_density_floor']) > Fraction(2492,100000)
        assert exchange['gates_per_spin_at_ground_energy_density'] > .02264 and exchange['size_independent_energy_floor'] > .15849
        assert read('hall_dressing')['check']['states'] == 1080
    finite, bounds = read('finite')['rows'], read('band_coordinates')['rows']
    with np.load(ROOT / 'data' / 'energy' / f'finite_coefficients_{mode}.npz', allow_pickle=False) as archive:
        assert len(archive.files) == len(bounds) == len(finite)
        for index, (model, point) in enumerate(zip(finite, bounds)):
            radius = point['box_range']
            coefficients = archive[f'model_{index}']
            assert coefficients.shape == (3, 2*radius+1, 2*radius+1)
            assert coefficients.dtype.kind == 'i' and model['lower_band_chern_certified'] == -1
            assert point['x'][0] <= point['gap'][0]/point['speed'][1] <= point['gap'][1]/point['speed'][0] <= point['x'][1]
            assert point['y'][0] <= point['cost'][0]/point['speed'][1] <= point['cost'][1]/point['speed'][0] <= point['y'][1]
    paths = read('geometry_resources')
    assert paths['paths'][0]['trivial'] == 0 and paths['intervals']['metric_floor'] > 0
    grid = read('thermal_extension')
    assert np.asarray(grid['cells']).shape == (len(grid['temp_edges'])-1, len(grid['u_edges'])-1)
    assert grid['temp_edges'][0] == 0 and all(np.diff(grid['temp_edges']) > 0)
    assert grid['temp_edges'][-1] == 1.25 and max(grid['cells'][-1]) == 0
    assert grid['lower_endpoint'] < -1 < 2 < grid['upper_endpoint']
    assert len(grid['rows']) == 401 and grid['beta_max'] == 20 and grid['beta_steps_per_unit'] == 20
    assert all(low <= high and mlow <= mhigh for low,high,mlow,mhigh in grid['rows'])
    projector = read('projector_bands')
    metric_cases = read('orbital_metric')['models']
    twists = read('twist_energy')
    assert all(row['max_energy_over_gap'] < .5 and row['min_purity_gap'] > 0 and
               np.isclose(row['chern'],twists['reference_chern']) for row in twists['mixtures'])
    assert twists['equal_mixture_purity_gap'] == 0 and twists['equal_mixture_excitation'] == .5
    assert [row['branch'] for row in metric_cases] == ['occupation', 'translated', 'internal chain']
    assert all(0 < row['metric_floor'] <= row['orbital_floor'] <= row['matching'] and
               abs(abs(row['degree']) - 1) < 2e-4 for row in metric_cases)
    assert projector['finite']['unsigned_square_bandwidth'] == 5.
    assert all(0 < row['projection_floor'] <= row['flat_floor'] < row['cost_interval'][1] for row in projector['models'])
    for row in projector['models']:
        assert row['dominant_bonds_absent'] and row['flat_max_center']+row['flat_coefficient_error'] < 2**-.5
        assert row['projection_floor'] < row['adapted_chern_floor'] < row['flat_floor']
        assert 0 < row['metric_floor'] < row['cost_interval'][0]
    flattening = projector['finite']['polynomial_flattening']
    assert [row['iteration'] for row in flattening] == [0,2,4,7]
    assert all(row['lower']-2e-13 <= row['cost'] <= row['upper']+2e-13 and row['projector_error'] < 2e-13
               and abs(row['gap']-flattening[0]['gap']) < 4e-13 for row in flattening)
    assert flattening[-1]['upper']-flattening[-1]['lower'] < 1e-6
    sizes = read('hubbard_sizes')
    assert all(abs(row['filling']-1)<2e-11 and row['energy']<=row['upper']+2e-11 and
               row['fock_dimension']==4**int(np.prod(row['shape'])) for row in sizes['thermal'])
    rotation = read('rotation_batch')
    assert rotation['asymptotic_t_upper'] == 2375/32 == 8+2*sum(rotation['stage_costs'])
    assert rotation['ideal_block_margin_sample'] >= rotation['ideal_block_margin_floor'] > rotation['synthesized_margin_floor'] > rotation['energy_target']
    assert max(rotation['temporary_and_branch_error'], rotation['phased_weight_erase_error'],
               rotation['butterfly_error'], rotation['fourier_matrix_error']) < 2e-14
    kramers = read('kramers_check')
    assert all(row['commutant_dimension'] == 1 for row in kramers['models'] if row['spin_mixing'] > 0)
    assert kramers['dimer_frame_error'] < 2e-15 and all(row['node_norm'] == 1. for row in kramers['models'])
    assert all(0 < row['theorem_energy_floor'] <= row['flat_row_cost']*row['gap_floor'] <= row['bulk_mesh_excess']+1e-10 for row in kramers['models'])
    thermal = read('hubbard_cluster')['thermal']
    assert all(row['energy'] <= row['upper']+1e-12 for row in thermal)
    assert read('twist_gap')['min_gap_floor'] > 0
    assert abs(read('cluster_crossing')['root'] - 2*np.sqrt(3)) < 1e-12
    bulk = read('hubbard_variation')
    assert bulk['passed'] and bulk['cluster_residual'] < 1e-9
    density = np.asarray(bulk['density'])
    assert density.shape == (len(bulk['temp_edges'])-1, len(bulk['u_edges'])-1) and np.all(density >= 0)
    point = next(row for row in bulk['curves'] if row['temperature']==.2 and row['coupling']==2)
    assert point['upper'] < point['mass_one_upper'] < point['original_secant']
    assert point['count'] >= point['spectral_count'] > 0
    torus = read('hubbard_scan')
    assert all(abs(row['filling']-1) < 3e-11 for row in torus['thermal'])
    assert max(row['residual'] for row in torus['ground']) < 5e-8
    flux = read('hubbard_flux_scan')['records']
    assert all(row['minimum_link']>0 and row['maximum_flux']<np.pi and row['max_residual']<1e-6 for row in flux)
    assert rotation['arbitrary_rotation_upper'] == 1409/32 and read('plaquette_circuit')['arbitrary_rotation_ceiling'] == .426171
    thermal_readout = read('thermal_natural_noise')
    design = thermal_readout['design']
    failure = thermal_readout['pointwise_failure_probability']
    assert np.isclose(2*len(design['beta'])*len(design['shots_per_bilinear'])*len(design['couplings'])*failure,
                      1-design['confidence'])
    optimized_witness = {row['beta']:row for row in read('covariance_distance')['rows']}
    for row in thermal_readout['rows']:
        modes = 2*row['cells']
        indices = np.triu_indices(2*modes,1)
        weights = 1 + abs(indices[0]%modes - indices[1]%modes)
        flip = design['readout_bit_flip_probability']
        uncertainty = design['readout_calibration_error']
        visibility = (1-2*flip)**weights
        bias = np.maximum((1-2*(flip-uncertainty))**weights / visibility - 1,
                          1-(1-2*(flip+uncertainty))**weights / visibility)
        assert row['bilinears'] == len(weights)
        for measurement_index, outcomes in enumerate(row['readout']):
            shots = outcomes['shots_per_setting_per_batch']
            assert outcomes['total_shots'] == 2*shots*len(weights)
            observed = np.array(outcomes['first']['validation_plus'])
            pilot = np.zeros((2*modes,2*modes))
            pilot[indices] = (2*np.array(outcomes['first']['pilot_plus'])/shots-1)/visibility
            natural_kernel, natural_weight = frozen_witness(pilot-pilot.T)
            trials = [(natural_kernel[indices], natural_weight, outcomes['first_lower_per_cell'])]
            if row['beta'] in optimized_witness:
                alternative = optimized_witness[row['beta']]
                fixed = np.array(alternative['witness_upper_triangle'])
                denom = alternative['witness_denominator']
                problem = nx.Graph()
                problem.add_weighted_edges_from((int(left),int(right),int(abs(value))) for left,right,value in zip(*indices, fixed) if value)
                matching = sum(problem[left][right]['weight'] for left,right in nx.max_weight_matching(problem))/denom
                kernel = np.zeros_like(pilot)
                kernel[indices] = fixed/denom
                assert abs(matching-alternative['matching_weight'])<1e-12 and np.linalg.norm(kernel-kernel.T,2) <= 1
                exact = (fixed/denom @ row['gamma_upper']-matching-1e-9)/row['cells']
                assert abs(exact-alternative['lower']) < 1e-10 and alternative['upper']>=exact
                trials.append((fixed/denom, matching, alternative['readout'][measurement_index]['lower_per_cell']))
            for coeff, matching, published in trials:
                allowance = min(abs(coeff)@bias, np.sqrt(modes)*np.linalg.norm(coeff*bias))
                allowance += np.sqrt(2*np.log(1/failure)/shots)*np.linalg.norm(coeff/visibility)
                lower = max(0, (coeff/visibility)@(2*observed/shots-1)-matching-allowance-1e-10)/row['cells']
                assert abs(lower-published)<1e-10
    short = read('short_range_certificate')['rows']
    fractional = read('projected_filling')
    assert all(abs(row['degree'])==1 and row['homotopy_margin']>0 for row in short)
    assert 0 < fractional['chemical'] < fractional['margin_floor'] and all(abs(row['vacuum_threshold'])<1e-9 for row in fractional['finite'])
    if mode == 'full':
        assert len(bounds) == 7 and len(thermal) == 33
        assert len(sizes['thermal']) == 3*4*4 and grid['mesh'] == 1024
        means = [row for row in sizes['twist_means'] if row['coupling']==2.]
        assert [row['shape'] for row in means] == [[2,2],[3,2],[4,2]]
        assert np.allclose([row['mean'] for row in means],[-1.52843650,-1.53139479,-1.53214169],rtol=0,atol=1e-8)
        assert all(row['interval'][1] < -1 and row['mean_upper'] < -1 for row in means)
        assert projector['models'][0]['flat_fraction_floor'] > .815 and projector['models'][1]['flat_fraction_floor'] > .6436
        assert projector['models'][1]['metric_floor'] == .297231 and rotation['projector_count_floor'] == 1.007887
        assert density.shape==(60,60) and abs(bulk['mass_closure'][-1]-2.45845812)<1e-7
        assert point['upper'] < -1.31209 and point['count'] >= .393349 and point['spectral_count'] >= .224552
        assert point['mass']==1.75 and point['fraction']==.75 and point['free_certified_upper'] < -1.0503
        assert len(torus['thermal'])==28 and len(torus['ground'])==7 and all(row['dimension']==48620 for row in torus['ground'])
        at_two = [row['energy'] for row in torus['thermal'] if row['coupling']==2]
        assert abs(np.mean(at_two)+1.53214169) < 1e-8
        assert all(.5 < row['sampled_gap'] and row['maximum_flux']<.65 for row in flux if row['shape']==[3,3])
        assert {(row['mesh'],row['coupling'],round(row['chern'])) for row in flux if row['shape']==[3,3]} == {(resolution,coupling,number) for resolution in (5,7) for coupling,number in ((2,-1),(4,0))}
        assert paths['intervals']['metric_floor'] == .344367
        assert .01503 < paths['renyi']['fraction'] < .01504
        entropy = read('entropy_witness')
        assert np.isclose(entropy['ground_lower'], np.log(6/5)) and .0965 < entropy['ground_fraction'] < .0966
        ratios = {entry['target']: entry['ratio'] for entry in read('range_comparison')['pairs']}
        assert ratios[1e-5] < 1 < ratios[1e-4]
        at_two = next(row for row in thermal if row['coupling'] == 2.)
        assert abs(at_two['energy']+1.6638659) < 1e-7 and abs(at_two['upper']+1.2339235) < 1e-7
        circuit = read('plaquette_circuit')
        assert circuit['construction_ceiling'] == .829253 and circuit['spectrum_floor'] >= .03386
        summary = json.loads((ROOT / 'results' / 'energy' / 'fixed_range_summary_full.json').read_text(encoding='utf8'))
        certified = [row['certified_upper'] for row in summary['rows'] if row.get('certified_upper') is not None]
        assert .0607 < summary['universal_lower'] < .0609 and min(certified) < .15037
        best = next(row for row in short if row['range']==3)
        assert best['electron_ceiling'] < .29153 and best['coefficient_ceiling']/summary['universal_lower'] < 2.40
        assert best['gap_floor']/max(best['velocity_ceilings']) > .95
        assert fractional['one_third_floor']>.1058 and fractional['chemical']==.137
        assert {(row['mesh'], row['beta'],round(row['electron_chern'])) for row in thermal_readout['chern']} == {(mesh,beta,-1) for mesh in (7,11) for beta in (2,5)}
        assert all(.80 < row['minimum_link_modulus'] < .99 and row['maximum_plaquette_phase']<.55 for row in thermal_readout['chern'])
        for beta, lower, noisy in ((2.,.9380,.7927),(5.,1.0086,.8584)):
            entry = optimized_witness[beta]
            assert lower < entry['lower'] < lower+.0001 and entry['upper'] - entry['lower'] < .0035
            assert noisy < entry['readout'][1]['lower_per_cell'] < noisy+.0001
        local = {(row['model'], tuple(row['modulation'])): row for row in read('local_bound')['rows']}
        assert local[('honeycomb', (1., 0.))]['local_bound'] > .2067 and local[('square', (1.5, 4.))]['local_bound'] > .1989
        natural = [row for row in read('natural_orbital')['rows'] if row['coupling'] == 2.]
        assert len(natural) == 3 and all(.54 < row['natural_orbital_gates'] < .551 for row in natural)
        assert all(row['purity_deficit'] < .01 for row in read('natural_orbital')['rows'])
    print(f'{mode}: {len(bounds)} Fourier models, {len(thermal)} cluster energies, figure coordinates and numerical bounds verified')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Check archive integrity and the numerical values used in the figures.')
    parser.add_argument('mode', choices=('smoke', 'full'))
    main(parser.parse_args().mode)
