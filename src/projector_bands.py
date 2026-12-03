import argparse
import json
import math
from pathlib import Path

import numpy as np
from mpmath import iv
from threadpoolctl import threadpool_limits

from hubbard_cluster import hopping
from matching_energy import optimal_matching


OUTPUT = Path(__file__).resolve().parents[1]/'results'/'energy'
SCALE = 2**20


def periodic_grid(mesh):
    iv.dps = 35
    points = 2*np.pi*np.arange(mesh)/mesh
    sine, cosine = np.sin(points), np.cos(points)
    for index in range(mesh):
        angle = 2*iv.pi*index/mesh
        for actual, exact in ((sine[index],iv.sin(angle)), (cosine[index],iv.cos(angle))):
            assert float(exact.a)-2e-15 <= actual <= float(exact.b)+2e-15
    return sine, cosine


def fields(name, mesh, sine, cosine):
    first, second = np.indices((mesh,mesh),dtype=np.int32)
    difference = (second-first)%mesh
    if name=='honeycomb':
        vector = [1+cosine[first]+cosine[second],sine[first]+sine[second],
                  (sine[first]-sine[second]+sine[difference])/3]
        deriv_x = [-sine[first],cosine[first],(cosine[first]-cosine[difference])/3]
        deriv_y = [-sine[second],cosine[second],(-cosine[second]+cosine[difference])/3]
    else:
        vector = [sine[first],sine[second],cosine[first]+cosine[second]-1]
        deriv_x = [cosine[first],0*first,-sine[first]]
        deriv_y = [0*second,cosine[second],-sine[second]]
    return np.array(vector),np.array(deriv_x),np.array(deriv_y)


def fourier_box(normal, mesh, sine, cosine):
    first,second=np.indices((mesh,mesh),dtype=np.int32)
    quantized=np.rint(normal*SCALE).astype(np.int64).reshape(3,-1)
    channels=np.stack((quantized[0],quantized[1],quantized[2]))
    trig_sine=np.rint(sine*SCALE).astype(np.int64)
    trig_cosine=np.rint(cosine*SCALE).astype(np.int64)
    centers=[]
    for shift_x in range(-2,3):
        for shift_y in range(-2,3):
            indices=((shift_x*first+shift_y*second)%mesh).ravel()
            real=channels@trig_cosine[indices]
            imag=channels@trig_sine[indices]
            centers.append(((real[0]+imag[1],imag[0]-real[1]),(real[2],imag[2])))
    assert mesh**2 * SCALE**2 * 3 < np.iinfo(np.int64).max
    return np.array(centers,dtype=np.float64)/(mesh**2 * SCALE**2)


def model(name, mesh):
    sine,cosine=periodic_grid(mesh)
    vector,deriv_x,deriv_y=fields(name,mesh,sine,cosine)
    energy=np.linalg.norm(vector,axis=0)
    normal=vector/energy
    half_step=math.pi/mesh
    minimum=float(energy.min())
    gap_floor=1. if name=='square' else math.sqrt(minimum**2-26*half_step**2-1e-12)
    assert gap_floor>.8
    slopes=[(derivative-normal*np.sum(normal*derivative,axis=0))/energy for derivative in (deriv_x,deriv_y)]
    sampled_g=[float(np.max(np.linalg.norm(slope,axis=0)))/2 for slope in slopes]
    g_upper=[.5,.5] if name=='square' else [value+9*half_step+1e-10 for value in sampled_g]
    jacobian=np.sum(normal*np.cross(slopes[0],slopes[1],axis=0),axis=0)
    degree=float(np.pi*np.mean(jacobian))
    assert abs(degree-1)<1e-9
    centers=fourier_box(normal,mesh,sine,cosine)
    error=20*math.pi**2/(3*mesh**2)+6/SCALE
    lower_abs=np.maximum(0,np.abs(centers)-error)
    tail_upper=math.sqrt(max(0,1-np.sum(lower_abs**2)+1e-12))
    measured=float(np.max(np.abs(centers)))
    flat_max=max(tail_upper,measured+error)
    flat_floor=math.floor(1e6*gap_floor*(1-flat_max))/1e6
    energy_error=4*math.pi**2/(3*mesh**2)+1e-12
    cost=float(np.mean(energy)-1)
    assert flat_floor>0 and cost-energy_error>flat_floor
    weak_rows = flat_max < 1/math.sqrt(2)
    old_constant = (1-1/math.sqrt(2))*2*gap_floor/(72*math.pi*math.prod(g_upper))
    global_constant = old_constant*9/(1+math.sqrt(2))**2
    local_constant = 9*old_constant if weak_rows else global_constant
    determinant = np.sum(vector*np.cross(deriv_x,deriv_y,axis=0),axis=0)
    jacobian_upper = float(np.mean((abs(determinant)+16*half_step+1e-10)**2 /
                                   np.maximum(gap_floor, energy-2.41*half_step-1e-10)**7)) + 1e-8
    metric_floor = math.floor(1e6*8/(9*math.pi**2*jacobian_upper))/1e6
    assert weak_rows and 0 < metric_floor <= cost+energy_error
    return dict(model=name,mesh=mesh,physical_cost=cost,cost_interval=[cost-energy_error,cost+energy_error],
                gap_interval=[gap_floor,minimum+1e-12],projector_slope_sampled=sampled_g,projector_slope_upper=g_upper,
                projection_floor=global_constant, adapted_chern_floor=local_constant, dominant_bonds_absent=weak_rows,
                previous_chern_floor=old_constant, metric_floor=metric_floor, metric_moment_upper=jacobian_upper,
                dimensionless_flat_floor=1-flat_max, degree=degree,
                flat_floor=flat_floor,flat_max_center=measured,flat_coefficient_error=error,tail_upper=tail_upper,
                flat_fraction_floor=flat_floor/(cost+energy_error),threshold=-1.)


def finite_check(side):
    cells=side**2
    square=hopping((side,side),[0.,0.])
    honey=np.zeros_like(square)
    for first,second in np.ndindex((side,side)):
        source=2*(first*side+second)
        for shift_x,shift_y in ((0,0),(-1,0),(0,-1)):
            target=2*(((first+shift_x)%side)*side+(second+shift_y)%side)+1
            honey[source,target]+=1
            honey[target,source]+=1
        for shift_x,shift_y in ((1,0),(0,-1),(-1,1)):
            target=2*(((first+shift_x)%side)*side+(second+shift_y)%side)
            for orbital in (0,1):
                weight=(2*orbital-1)*1j/6
                honey[source+orbital,target+orbital]+=weight
                honey[target+orbital,source+orbital]+=weight.conjugate()
    def real_kernel(matrix):
        return np.block([[matrix.imag,matrix.real],[-matrix.real,matrix.imag]])
    energies,frame=np.linalg.eigh(honey)
    flat=(frame*np.sign(energies))@frame.conj().T
    def cost(one):
        ground_energy = -.5*np.abs(np.linalg.eigvalsh(one)).sum()
        return float((optimal_matching(real_kernel(one))-ground_energy)/cells)
    kernel=real_kernel(square)
    assert np.allclose(np.abs(kernel).sum(axis=1),5) and np.isclose(np.linalg.norm(abs(kernel),2),5)
    for matrix in (square,honey):
        assert abs(optimal_matching(real_kernel(matrix))/cells+1)<2e-12
    flat_cost = cost(flat)
    assert cost(honey)>=min(abs(energies))*flat_cost-1e-12
    rng=np.random.default_rng(2046)
    diagonal=rng.uniform(.1,14.,len(energies))
    reshaped=(frame*(np.sign(energies)*diagonal))@frame.conj().T
    checks=[(np.min(abs(energies)),cost(honey)),(min(diagonal),cost(reshaped))]
    assert all(actual>=gap*flat_cost-1e-12 for gap,actual in checks)
    reference_projector = frame[:,energies<0] @ frame[:,energies<0].conj().T
    target_gap = float(min(abs(energies)))
    bandwidth = float(max(abs(energies)))
    normalized = honey/bandwidth
    scaled_gap = target_gap/bandwidth
    iterations = []
    for iteration in range(8):
        if iteration in (0,2,4,7):
            current = (target_gap/scaled_gap)*normalized
            eigenvalues, eigenvectors = np.linalg.eigh(current)
            occupied = eigenvectors[:,eigenvalues<0]
            projector_error = float(np.linalg.norm(occupied @ occupied.conj().T-reference_projector,2))
            current_gap = float(np.min(abs(eigenvalues)))
            actual = cost(current)
            lower, upper = target_gap*flat_cost, target_gap*flat_cost/scaled_gap
            assert projector_error < 2e-13 and abs(current_gap-target_gap) < 2e-13
            assert lower-2e-13<=actual<=upper+2e-13
            iterations.append(dict(iteration=iteration,gap=current_gap,projector_error=projector_error,
                                   cost=actual,lower=lower,upper=upper))
        normalized = (3*normalized-normalized @ normalized @ normalized)/2
        scaled_gap = (3*scaled_gap-scaled_gap**3)/2
    assert iterations[-1]['upper']-iterations[-1]['lower'] < 1e-6
    return dict(side=side,unsigned_square_bandwidth=5.,signed_square_bandwidth=float(np.linalg.norm(kernel,2)),
                all_sector_floor=2*.6193666/5,finite_flat_cost=flat_cost,finite_honeycomb_cost=cost(honey),
                spectral_checks=checks,polynomial_flattening=iterations)


def main(mode):
    if mode=='full':
        assert json.loads((OUTPUT/'projector_bands_smoke.json').read_text())['passed']
    with threadpool_limits(limits=1):
        mesh=96 if mode=='smoke' else 768
        records=[model(name,mesh) for name in ('square','honeycomb')]
        checks=finite_check(4 if mode=='smoke' else 6)
    result=dict(mode=mode,passed=True,models=records,finite=checks)
    (OUTPUT/f'projector_bands_{mode}.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(mode,[(row['model'],row['cost_interval'],row['flat_floor'],row['flat_fraction_floor']) for row in records])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Enclose the lower energy bound from the occupied projector on square and honeycomb lattices.')
    parser.add_argument('mode',choices=('smoke','full'))
    main(parser.parse_args().mode)
