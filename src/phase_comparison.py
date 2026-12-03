import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
from mpmath import iv
from scipy.integrate import quad
from threadpoolctl import threadpool_limits

from hubbard_cluster import SIGMA, sector_matrix
from matching_energy import optimal_matching


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results' / 'energy'


def matrix_blocks(sector, angle):
    if sector == 'chern':
        local = -SIGMA[2]
        terms = {(1, 0): (SIGMA[2]-1j*SIGMA[0])/2, (0, 1): (SIGMA[2]-1j*SIGMA[1])/2}
    else:
        local = -2*SIGMA[2]
        terms = {(1, 0): np.diag([.5,0]), (0, 1): np.diag([0,-.5])}
    cosine, sine = math.cos(angle/2), math.sin(angle/2)
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    return rotation @ local @ rotation.T, {key: rotation @ block @ rotation.T for key, block in terms.items()}


def real_space(side, sector, angle, twist=(0.,0.)):
    local, terms = matrix_blocks(sector, angle)
    matrix = np.kron(np.eye(side**2), local).astype(complex)
    for horizontal, vertical in np.ndindex(side, side):
        start = 2*(side*horizontal+vertical)
        for (delta_x, delta_y), term in terms.items():
            end = 2*(side*((horizontal+delta_x) % side)+(vertical+delta_y) % side)
            phase = np.exp(1j*(delta_x*twist[0]+delta_y*twist[1])/side)
            matrix[start:start+2, end:end+2] += phase*term
            matrix[end:end+2, start:start+2] += (phase*term).conj().T
    return matrix


def bloch_checks(sector, angle, mesh):
    local, terms = matrix_blocks(sector, angle)
    points = 2*np.pi*np.arange(mesh)/mesh
    horizontal, vertical = np.meshgrid(points, points, indexing='ij')
    matrix = np.broadcast_to(local, (mesh,mesh,2,2)).astype(complex).copy()
    derivatives = np.zeros((2,mesh,mesh,2,2), complex)
    for shift, term in terms.items():
        forward = np.exp(1j*(shift[0]*horizontal+shift[1]*vertical))[:,:,None,None]*term
        backward = forward.conj().swapaxes(-1,-2)
        matrix += forward + backward
        for axis, displacement in enumerate(shift):
            derivatives[axis] += 1j*displacement*(forward-backward)
    levels, vectors = np.linalg.eigh(matrix)
    frames = vectors[:,:,:,0]
    link_x = np.sum(frames.conj()*np.roll(frames,-1,axis=0), axis=-1)
    link_y = np.sum(frames.conj()*np.roll(frames,-1,axis=1), axis=-1)
    flux = np.angle(link_x*np.roll(link_y,-1,axis=0)*np.roll(link_x.conj(),-1,axis=1)*link_y.conj())
    charge = float(flux.sum()/(2*np.pi))
    speeds = np.max(abs(np.linalg.eigvalsh(derivatives)), axis=(1,2,3)).tolist()
    edges = [float(levels[:,:,1].min()), float(levels[:,:,1].max())]
    assert min(abs(link_x).min(), abs(link_y).min()) > .8 and np.max(abs(flux)) < 1
    assert np.allclose(edges, [1,3], atol=2e-12, rtol=0) and np.allclose(speeds,[1,1],atol=2e-12,rtol=0)
    assert abs(abs(charge)-(sector=='chern')) < 2e-12
    return dict(sector=sector, angle=angle, gap_and_edge=edges, speeds=speeds, chern=charge,
                max_plaquette_flux=float(np.max(abs(flux))))


def finite_checks(side, sector, angle):
    matrix = real_space(side, sector, angle)
    cells = side**2
    kernel = np.block([[matrix.imag, matrix.real], [-matrix.real, matrix.imag]])
    optimum = optimal_matching(kernel)/cells
    expected = -(1 if sector=='chern' else 2)*math.cos(angle)
    assert abs(optimum-expected) < 5e-13
    return dict(side=side, sector=sector, angle=angle, matching_per_cell=optimum,
                residual=float(abs(optimum-expected)))


def interaction_checks(couplings):
    rows = []
    cells = 4
    for sector in ('trivial','chern'):
        hopping = real_space(2,sector,0,(math.pi/2,math.pi/3))
        fock = [sector_matrix(hopping, filling) for filling in range(2*cells+1)]
        one_levels, vectors = np.linalg.eigh(hopping)
        free_energy = sum(np.minimum(one_levels, 0))
        occupied = vectors[:,one_levels < 0]
        density = occupied @ occupied.conj().T
        trial_w = sum(np.linalg.det(density[start:start+2,start:start+2]).real
                      -.5*np.trace(density[start:start+2,start:start+2]).real+.25
                      for start in range(0,2*cells,2))
        for coupling in couplings:
            levels = np.sort(np.concatenate([np.linalg.eigvalsh(block+np.diag(coupling*interaction))
                                             for block, interaction in fock]))
            energy = float(levels[0]/cells)
            assert free_energy-coupling*cells/4-2e-12 <= levels[0] <= free_energy+coupling*trial_w+2e-12
            if sector == 'trivial':
                assert abs(energy+2+coupling/4) < 2e-12 and levels[1]-levels[0] >= 1-2e-12
            rows.append(dict(sector=sector, side=2, coupling=coupling, energy=energy,
                         finite_gap=float(levels[1]-levels[0]), free_trial_w_per_cell=float(trial_w/cells)))
    return rows


def spectral_control(mesh):
    momenta = 2*np.pi*np.arange(mesh)/mesh
    horizontal, vertical = np.meshgrid(momenta, momenta, indexing='ij')
    energy = np.sqrt(1+2*(1-np.cos(horizontal))*(1-np.cos(vertical)))
    matrix = np.empty((mesh,mesh,2,2), dtype=complex)
    matrix[:,:,0,0] = np.cos(horizontal)+np.cos(vertical)-1
    matrix[:,:,1,1] = -matrix[:,:,0,0]
    matrix[:,:,0,1] = np.sin(horizontal)-1j*np.sin(vertical)
    matrix[:,:,1,0] = np.conj(matrix[:,:,0,1])
    residual = float(np.max(abs(np.linalg.eigvalsh(matrix)-np.stack((-energy,energy),axis=-1))))
    derivative = np.sin(np.pi/3)*(1-np.cos(np.pi))/np.sqrt(1+2*(1-np.cos(np.pi/3))*(1-np.cos(np.pi)))
    coefficients = abs(np.fft.fft2(energy)/mesh**2)
    assert residual < 3e-14 and abs(derivative-1) < 1e-14
    assert np.max(coefficients) == coefficients[0,0] and np.min(energy) == 1 and np.max(energy) == 3
    return dict(mesh=mesh, spectrum_residual=residual, velocity_at_extremum=float(derivative),
                largest_coefficient=float(coefficients[0,0]), zero_angle_trivial_cost=0,
                locality='exponential', momentum_of_x_velocity=[float(np.pi/3),float(np.pi)])


def enclose_rational(lower, upper, denominator=10**9):
    return [int(lower*denominator//1), int(-((-upper*denominator)//1))]


def moment_intervals(order):
    one = [Fraction(math.comb(2*power,power),2**power) for power in range(order+2)]
    square = [value**2 for value in one]
    polar = [2*one[power+1]*one[power]-square[power] for power in range(order+1)]
    energy = Fraction(3)
    moment = Fraction(0)
    for power in range(order+1):
        weights = [math.comb(power,degree)*8**(power-degree)*(-2)**degree for degree in range(power+1)]
        mean = sum(weight*value for weight,value in zip(weights,square)) / 9**power
        weighted = sum(weight*value for weight,value in zip(weights,polar)) / 9**power
        coeff = Fraction(math.comb(2*power,power),4**power)
        moment += coeff*weighted/3
        if power:
            energy -= 3*coeff*mean/(2*power-1)
    tail = Fraction(8,9)**(order+1)
    return dict(order=order, denominator=10**9, energy=enclose_rational(energy-3*tail,energy),
                polarization=enclose_rational(moment-9*tail,moment+9*tail))


def square_root_floor(values):
    roots = np.sqrt(values).astype(np.int64)
    roots -= roots*roots > values
    roots += (roots+1)*(roots+1) <= values
    assert np.all(roots*roots <= values) and np.all((roots+1)*(roots+1) > values)
    return roots


def tilted_trials(mesh):
    scale = 2**20
    iv.dps = 35
    nodes = []
    for index in range(mesh):
        enclosed = scale*iv.cos(2*iv.pi*index/mesh)
        nearest = round(float(enclosed.mid))
        assert enclosed.a >= nearest-1 and enclosed.b <= nearest+1 and abs(nearest) <= scale
        nodes.append(nearest)
    cosine = np.asarray(nodes,dtype=np.int64)
    sums = cosine[:,None]+cosine
    products = cosine[:,None]*cosine
    records = []
    for eighths in range(9,15):
        mass = Fraction(eighths,8)
        scaled_mass = int(mass*scale)
        squares = 2*scale**2+2*products-2*scaled_mass*sums+scaled_mass**2
        energy_low = square_root_floor(squares-12*scale)
        energy_high = square_root_floor(squares+12*scale)+1
        numerator = scaled_mass-sums
        pol_low = ((numerator-2)*scale)//np.where(numerator-2>=0,energy_high,energy_low)
        pol_high = -((-(numerator+2)*scale)//np.where(numerator+2>=0,energy_low,energy_high))
        norm = mesh**2*scale
        gap = 2-mass
        error_energy = Fraction(10,3*mesh**2)*(1+1/gap)
        error_pol = Fraction(10,3*mesh**2)*(1/gap+3/gap**2)
        mean_energy_low = Fraction(int(energy_low.sum()),norm)-error_energy
        mean_pol_low = Fraction(int(pol_low.sum()),norm)-error_pol
        mean_pol_high = Fraction(int(pol_high.sum()),norm)+error_pol
        assert 0 < mean_pol_low < mean_pol_high < 1
        intercept = mean_energy_low-(mass-1)*mean_pol_high-1
        penalty = (1-mean_pol_low**2)/4
        records.append(dict(mass=str(mass), intercept=str(intercept), penalty=str(penalty),
                            energy_lower=str(mean_energy_low),pol=[str(mean_pol_low),str(mean_pol_high)]))
    return records


def main(mode):
    smoke = mode == 'smoke'
    if not smoke:
        assert json.loads((RESULTS/'phase_comparison_smoke.json').read_text())['passed']
    denominator = 8 if smoke else 100
    mesh = 16 if smoke else 64
    integrated = quad(lambda horizontal: quad(lambda vertical: math.sqrt(1+2*(1-math.cos(horizontal))*(1-math.cos(vertical))),
                                               0, math.pi, epsabs=1e-12)[0], 0, math.pi, epsabs=1e-12)[0]/math.pi**2
    intervals = moment_intervals(48 if smoke else 192)
    energy_low,energy_high = (Fraction(value,intervals['denominator']) for value in intervals['energy'])
    polar_low,polar_high = (Fraction(value,intervals['denominator']) for value in intervals['polarization'])
    assert energy_low < integrated < energy_high and 0 < polar_low < polar_high < 1
    slope = (1-polar_low**2)/4
    trial_mesh = 64 if smoke else 1024
    trials = tilted_trials(trial_mesh)
    lines = [('1',energy_low-1,slope)]+[(row['mass'],Fraction(row['intercept']),Fraction(row['penalty'])) for row in trials]
    couplings = {Fraction(2*step,denominator) for step in range(denominator+1)}
    for place,(_,intercept,penalty) in enumerate(lines):
        for _,other_intercept,other_penalty in lines[:place]:
            if penalty != other_penalty:
                crossing = (intercept-other_intercept)/(penalty-other_penalty)
                if 0 < crossing < 2:
                    couplings.add(crossing)
    interaction_rows = []
    for coupling in sorted(couplings):
        strongest, selected = max((intercept-coupling*penalty,mass) for mass,intercept,penalty in lines)
        interaction_rows.append(dict(coupling=float(coupling),lower=str(energy_low-1-coupling*slope),
                                     coupling_exact=str(coupling),optimized_lower=str(strongest),mass=selected,
                                     upper=str(energy_high-1),trivial=0))
    iv.dps = 30
    rows = []
    for step in range(denominator+1):
        angle = (iv.pi*step)/(6*denominator)
        cosine = float(iv.cos(angle).mid)
        rows.append(dict(path_fraction=step/denominator, angle_degrees=30*step/denominator,
                         trivial=2*(1-cosine), chern=float(integrated-cosine)))
    assert abs(integrated-1.624123) < 1.e-6 and rows[0]['trivial']==0
    with threadpool_limits(limits=1):
        angles = np.linspace(0,np.pi/6,3 if smoke else 7)
        bloch = [bloch_checks(sector,angle,mesh) for angle in angles for sector in ('chern','trivial')]
        match = [finite_checks(side,sector,angle) for side in ((3,) if smoke else (3,4,5))
                 for angle in angles for sector in ('chern','trivial')]
        interacting = interaction_checks([0,1] if smoke else [0,.5,1,2,4])
    report = dict(mode=mode, passed=True, paths=rows, chern_energy_magnitude=float(integrated),
                  moments=intervals, interaction=interaction_rows, slope_ceiling=str(slope),
                  trial_mesh=trial_mesh, tilted_trials=trials,
                  universal_floor=1/(np.pi*((1+np.sqrt(5))/2)**2), maximum_mode_energy=3,
                  shared_gap=1, shared_directional_norms=[1,1], shared_positive_edges=[1,3],
                  maximum_norm_range=1, hopping_shifts=[[1,0],[0,1]], electronic_orbitals=2,
                  bloch_mesh=mesh, bloch=bloch, matching=match,
                  interacting_checks=interacting, spectral_control=spectral_control(mesh),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (RESULTS/f'phase_comparison_{mode}.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(mode, 'path endpoints', rows[0], rows[-1], 'largest matching residual', max(row['residual'] for row in match))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description='Check two bands under a common orbital rotation and an onsite interaction.')
    cli.add_argument('mode', choices=('smoke','full'))
    main(cli.parse_args().mode)
