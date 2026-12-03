import argparse
import hashlib
import json
import math
from pathlib import Path

import networkx as nx
import numpy as np
from numpy.polynomial import Polynomial


ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / 'data' / 'fixed_range' / 'design.json'
OUT = ROOT / 'results' / 'energy'


def parameters(family, delta):
    if family == 'axial_nearest':
        return 1, delta ** (2 / 3), delta ** (2 / 3)
    mass = delta if family == 'two_step' else delta * math.sqrt(1 + math.log(1 / delta))
    return 2, mass, delta / mass ** .25


def polynomial_candidates(polynomial, left, right):
    roots = polynomial.deriv().roots()
    inside = [float(root.real) for root in roots
              if abs(root.imag) < 1e-10 and left < root.real < right]
    return sorted([left, *inside, right])


def extrema(power, mass, transverse):
    variable = Polynomial([0., 1.])
    candidates = []
    for left, right, folded in ((0., 2., variable), (2., 4., 4. - variable)):
        squared = transverse ** 2 * folded * (2 - folded) + (variable ** power - mass) ** 2
        for level in polynomial_candidates(squared, left, right):
            folded_level = min(level, 4. - level)
            norm = math.hypot(transverse * math.sqrt(max(0., folded_level * (2 - folded_level))),
                              level ** power - mass)
            candidates.append((norm, level))
    gap, level = min(candidates)
    speed_squared = (transverse * variable) ** 2 + (1 - variable ** 2) * (
        power * (3. - variable) ** (power - 1)) ** 2
    speed = max(math.sqrt(max(0., speed_squared(cosine)))
                for cosine in polynomial_candidates(speed_squared, -1., 1.))
    return dict(single_particle_gap_J=gap, minimizing_ell=level,
                max_directional_derivative_J=speed, gap_over_derivative=gap/speed)


def components(power, mass, transverse, side):
    axis = 2 * np.pi * np.arange(side) / side
    angle_x, angle_y = np.meshgrid(axis, axis, indexing='ij')
    level = 2 - np.cos(angle_x) - np.cos(angle_y)
    return transverse*np.sin(angle_x), level**power-mass, transverse*np.sin(angle_y)


def wave_matrices(power, mass, transverse, side):
    first, second, third = components(power, mass, transverse, side)
    matrix = np.empty((side, side, 2, 2),dtype=complex)
    matrix[..., 0, 0] = third
    matrix[..., 1, 1] = -third
    matrix[..., 0, 1] = first-1j*second
    matrix[..., 1, 0] = first+1j*second
    return matrix


def torus_check(power, mass, transverse, side, cutoff):
    matrix = wave_matrices(power, mass, transverse, side)
    coefficients = np.fft.ifft2(-1j*matrix,axes=(0, 1))
    assert np.max(abs(coefficients.imag)) < cutoff
    coefficients = coefficients.real
    sites = np.array([(row, column, orbital) for row in range(side) for column in range(side)
                      for orbital in (0,1)], dtype=int)
    offsets_x = (sites[None,:,0]-sites[:,None,0]) % side
    offsets_y = (sites[None,:,1]-sites[:,None,1]) % side
    kernel = coefficients[offsets_x,offsets_y,sites[:,None,2],sites[None,:,2]]
    kernel[abs(kernel)<cutoff] = 0.
    assert np.max(abs(kernel+kernel.T)) < cutoff
    graph = nx.from_numpy_array(abs(kernel),create_using=nx.Graph)
    matching = nx.max_weight_matching(graph)
    assert len(matching)==side**2
    weights = [float(abs(kernel[first, second])) for first, second in matching]
    assert all(np.array_equal(sites[first,:2],sites[second,:2]) for first, second in matching)
    analytic_weight = (2. if power == 1 else 5.)-mass
    center = abs(coefficients[0,0,0,1])
    displaced = abs(coefficients).copy()
    displaced[0,0,:,:] = 0.
    eigenvalues = np.linalg.eigvalsh(1j*kernel)
    wavevals = np.linalg.eigvalsh(matrix).ravel()
    support = [(round(np.fft.fftfreq(side)[row]*side), round(np.fft.fftfreq(side)[column]*side))
               for row,column in zip(*np.nonzero(np.max(abs(coefficients),axis=(2,3))>cutoff))]
    return dict(torus_side=side, graph_vertices=len(graph), matching_edges=len(matching),
                observed_manhattan_range=max(abs(row)+abs(column) for row,column in support),
                optimal_matching='all intracell Majorana pairs', intracell_weight_J=float(center),
                largest_displaced_weight_J=float(displaced.max()),
                finite_exact_stab_energy_J_per_cell=float(-sum(weights)/(2*side**2)),
                matching_energy_formula_residual_J=abs(sum(weights)/side**2-analytic_weight)/2,
                finite_ground_energy_J_per_cell=float(-eigenvalues[len(eigenvalues)//2:].mean()/2),
                finite_positive_band_gap_J=float(eigenvalues[len(eigenvalues)//2]),
                native_vs_bloch_eigenvalue_residual_J=float(np.max(abs(eigenvalues-np.sort(wavevals)))))


def geometric_degree(power, mass, transverse, side):
    vectors = np.stack(components(power, mass, transverse, side),axis=-1)
    vectors /= np.linalg.norm(vectors,axis=-1)[...,None]
    along_x = np.roll(vectors,-1,axis=0)
    along_y = np.roll(vectors,-1,axis=1)
    diagonal = np.roll(along_x,-1,axis=1)

    def solid_angle(first,second,third):
        det = np.einsum('...i,...i->...',first,np.cross(second,third))
        dots = np.sum(first*second+second*third+third*first,axis=-1)
        return 2*np.arctan2(det,1+dots)

    area = solid_angle(vectors,along_x,diagonal)+solid_angle(vectors,diagonal,along_y)
    return float(np.sum(area)/(4*np.pi))


def bulk_excess(power, mass, transverse, side):
    axis = (np.arange(side)+.5)*np.pi/side
    cosines = np.cos(axis)
    squared_sines = np.sin(axis)**2
    total = 0.
    min_norm = np.inf
    for start in range(0,side,64):
        step = slice(start,min(start+64,side))
        level = 2-cosines[step,None]-cosines[None,:]
        parallel = level**power-mass
        tangential_sq = transverse**2*(squared_sines[step,None]+squared_sines[None,:])
        norm = np.sqrt(parallel**2+tangential_sq)
        difference = norm-parallel
        positive = parallel>=0.
        difference[positive] = tangential_sq[positive]/(norm[positive]+parallel[positive])
        total += float(difference.sum())
        min_norm = min(min_norm,float(norm.min()))
    return dict(quadrant_midpoint_side=side, excess_J_per_cell=total/(2*side**2),
                grid_minimum_positive_energy_J=min_norm)


def run_case(family, delta, settings, acceptance):
    power, mass, transverse = parameters(family,delta)
    test = torus_check(power,mass,transverse,settings['matching_torus_side'],
                       acceptance['effective_strength_tolerance_J'])
    assert test['native_vs_bloch_eigenvalue_residual_J'] < acceptance['maximum_torus_spectral_residual_J']
    assert test['matching_energy_formula_residual_J'] < acceptance['maximum_torus_matching_residual_J']
    assert test['observed_manhattan_range']==power
    extremum = extrema(power,mass,transverse)
    levels = [bulk_excess(power,mass,transverse,side) for side in settings['quadrant_midpoint_sides']]
    degrees = [dict(side=side,degree_d_hat=geometric_degree(power,mass,transverse,side))
               for side in settings['degree_sides']]
    assert all(abs(item['degree_d_hat']-1)<acceptance['max_abs_degree_deviation_from_one'] for item in degrees)
    assert all(item['grid_minimum_positive_energy_J'] >= extremum['single_particle_gap_J']-1e-12 for item in levels)
    estimate = levels[-1]['excess_J_per_cell']
    diff = abs(estimate-levels[-2]['excess_J_per_cell'])
    assert diff/estimate < acceptance['integral_mesh_change_relative']
    stability = -.5*((2 if power==1 else 5)-mass)
    scaled_gap = extremum['gap_over_derivative']
    scaled_excess = estimate/extremum['max_directional_derivative_J']
    return dict(family=family,control_delta=delta,power=power,mass=mass,transverse=transverse,
                exact_stab_J_per_cell=stability,ground_J_per_cell_quadrature=stability-estimate,
                excess_J_per_cell_quadrature=estimate,excess_over_derivative=scaled_excess,
                normalized_by_gap_power=scaled_excess/scaled_gap**(4/3 if power==1 else 1.5),
                mesh_difference_J_per_cell=diff,relative_mesh_change=diff/estimate,**extremum,
                quadrature_levels=levels,degree_checks=degrees,torus=test)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    mode = parser.parse_args().mode
    plan = json.loads(DESIGN.read_text(encoding='utf-8'))
    settings = plan[mode]
    checksum = hashlib.sha256(DESIGN.read_bytes()).hexdigest()
    OUT.mkdir(parents=True,exist_ok=True)
    if mode=='full':
        smoke = json.loads((OUT/'fixed_range_smoke.json').read_text(encoding='utf-8'))
        assert smoke['passed'] and smoke['design_sha256']==checksum
    rows = [run_case(family,2.**exponent,settings,plan['acceptance'])
            for exponent in settings['delta_powers_of_two'] for family in plan['families']]
    output = dict(mode=mode,passed=True,design_sha256=checksum,units=plan['energies'],
                  error_interpretation=plan['numerical_error'],rows=rows)
    (OUT/('fixed_range_'+mode+'.json')).write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(mode,len(rows),'native residual', max(row['torus']['native_vs_bloch_eigenvalue_residual_J'] for row in rows),
          'max relative refinement',max(row['relative_mesh_change'] for row in rows),
          'matching residual',max(row['torus']['matching_energy_formula_residual_J'] for row in rows))


if __name__=='__main__':
    main()
