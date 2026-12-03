import argparse
import json
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
from mpmath import iv

from centered_hubbard import mode_envelope


OUTPUT = Path(__file__).resolve().parents[1] / 'results' / 'energy'
BIN = 2**14
POL = 2**20
EXP = 2**30
FACTOR = 2**23
NANO = 10**9
STEPS = 20
MAX_BETA = 20


def histogram(mesh):
    iv.dps = 30
    differences = [1-iv.cos(iv.pi*(2*index+1)/mesh) for index in range(mesh//2)]
    bins = defaultdict(lambda: [0]*6)
    for index, first in enumerate(differences):
        for other in range(index+1):
            second = differences[other]
            energy = iv.sqrt(1+2*first*second)
            polarization = (1-first-second)/energy
            lower = int((energy*BIN).a)
            upper = int((energy*BIN).b)+1
            assert upper <= lower+2
            record = bins[lower]
            weight = 1 if index==other else 2
            record[0] += weight
            record[1] = max(record[1], upper)
            low = int((polarization*POL).a)-1
            high = int((polarization*POL).b)+1
            for column, value in enumerate((max(0,low), max(0,high), min(0,low), min(0,high)), start=2):
                record[column] += weight*value
    ordered = sorted(bins)
    values = np.array([bins[lower] for lower in ordered], dtype=np.int64).T
    frequency, upper, pos_low, pos_high, neg_low, neg_high = values
    lower = np.array(ordered, dtype=np.int64)
    assert frequency.sum() == (mesh//2)**2
    def exponential(edge, high):
        scaled = EXP * iv.exp(-iv.mpf(int(edge))/(BIN*STEPS))
        return int(scaled.b)+1 if high else int(scaled.a)
    unit_low = np.array([exponential(edge, False) for edge in upper], dtype=np.int64)
    unit_high = np.array([exponential(edge, True) for edge in lower], dtype=np.int64)
    boltz_low = np.full(len(ordered), EXP, dtype=np.int64)
    boltz_high = boltz_low.copy()
    energy_error = 8*Fraction(355,113)**2/(3*mesh**2)
    measure = (mesh//2)**2 * FACTOR
    rows = []
    for index in range(STEPS*MAX_BETA+1):
        tanh_low = (EXP-boltz_high)*FACTOR // (EXP+boltz_high)
        tanh_high = ((EXP-boltz_low)*FACTOR + EXP+boltz_low-1) // (EXP+boltz_low)
        energy_low = -Fraction(int((frequency*upper) @ tanh_high),measure*BIN)-energy_error
        energy_high = -Fraction(int((frequency*lower) @ tanh_low),measure*BIN)+energy_error
        moment_low = Fraction(int(pos_low @ tanh_low + neg_low @ tanh_high), measure*POL)-4*energy_error
        moment_high = Fraction(int(pos_high @ tanh_high + neg_high @ tanh_low), measure*POL)+4*energy_error
        rows.append([math.floor(energy_low*NANO), math.ceil(energy_high*NANO),
                     math.floor(moment_low*NANO), math.ceil(moment_high*NANO)])
        boltz_low = (boltz_low*unit_low)//EXP
        boltz_high = (boltz_high*unit_high+EXP-1)//EXP
    return rows


def temperature_envelopes(rows):
    energies = [Fraction(row[1],NANO) for row in rows]
    integrals = [Fraction(0)]
    for left, right in zip(energies,energies[1:]):
        integrals.append(integrals[-1]+(left+right)/(2*STEPS))
    def primitive(beta):
        if beta >= MAX_BETA:
            return integrals[-1]+(beta-MAX_BETA)*energies[-1]
        index = math.floor(beta*STEPS)
        width = beta-Fraction(index,STEPS)
        return integrals[index]+width*(energies[index]+width*STEPS*(energies[index+1]-energies[index])/2)
    def upper_energy(beta):
        if beta >= MAX_BETA:
            return energies[-1]
        index = math.floor(beta*STEPS)
        return energies[index]+(beta*STEPS-index)*(energies[index+1]-energies[index])
    def square(first, last):
        clipped = min(first, Fraction(MAX_BETA))
        end = min(last, Fraction(MAX_BETA)) if last is not None else Fraction(MAX_BETA)
        low, high = Fraction(1), Fraction(-1)
        for index in range(math.floor(clipped*STEPS),min(len(rows)-1,math.floor(end*STEPS))+1):
            if index == len(rows)-1:
                low = min(low,Fraction(rows[index][2],NANO)-Fraction(5,NANO))
                high = max(high,Fraction(rows[index][3],NANO)+Fraction(5,NANO))
            else:
                first_weight = max(0,clipped*STEPS-index)
                last_weight = min(1,end*STEPS-index)
                for fraction in (first_weight,last_weight):
                    low = min(low, ((1-fraction)*rows[index][2]+fraction*rows[index+1][2])/NANO-Fraction(9,16*STEPS**2))
                    high = max(high, ((1-fraction)*rows[index][3]+fraction*rows[index+1][3])/NANO+Fraction(9,16*STEPS**2))
        low, high = max(-1,low), min(1,high)
        return (0 if low<=0<=high else min(low**2,high**2)), max(low**2,high**2)
    return primitive, upper_energy, square


def main(mode):
    small = mode=='smoke'
    if not small:
        assert json.loads((OUTPUT/'thermal_extension_smoke.json').read_text())['passed']
    mesh = 48 if small else 1024
    rows = histogram(mesh)
    legacy = json.loads((OUTPUT/f'thermal_cert_{mode}.json').read_text())
    for source in legacy['rows']:
        index = 2*source['beta_tenths']
        old = source['energy_interval_nano']
        assert max(old[0],rows[index][0])<=min(old[1],rows[index][1])
        if not small:
            rows[index][:2] = [max(old[0],rows[index][0]),min(old[1],rows[index][1])]
    points = np.pi*(np.arange(mesh)+.5)/mesh
    loss = 1-np.cos(points)
    energy = np.sqrt(1+2*np.outer(loss,loss))
    polarization = (1-loss[:,None]-loss)/energy
    for index in [0,19,100,101,213,399,400]:
        factor = np.tanh(index*energy/(2*STEPS))
        for value, endpoints in [(-np.mean(energy*factor), rows[index][:2]),(np.mean(polarization*factor), rows[index][2:])]:
            assert endpoints[0]<=value*NANO<=endpoints[1]
    primitive, upper_energy, square = temperature_envelopes(rows)
    inverse = mode_envelope(legacy)
    geometry = json.loads((OUTPUT/f'geometry_resources_{mode}.json').read_text())
    bulk = json.loads((OUTPUT/f'band_mass_{mode}.json').read_text())
    cost = Fraction(bulk['mass_one_cost_micro'][0],10**6)
    ground_moment = [Fraction(str(value)) for value in geometry['intervals']['moment']]
    ground_square = min(abs(value) for value in ground_moment)**2,max(abs(value) for value in ground_moment)**2
    assert ground_moment[0]*ground_moment[1]>0
    temp_den = 40 if small else 240
    coupling_den = 4 if small else 72
    temp = [Fraction(index,temp_den) for index in range(5*temp_den//4+1)]
    couplings = [Fraction(index,coupling_den) for index in range(-7*coupling_den//2,7*coupling_den//2+1)]
    percentages = np.arange(1,101,dtype=np.int64)[:,None]
    def corrections(bounds):
        lower, upper = bounds
        return np.array([math.ceil(NANO*max(0,right*(1-lower),-left*(1+upper))/4) for left,right in zip(couplings,couplings[1:])],dtype=np.int64)
    ground = math.floor(cost*NANO)-corrections(ground_square)
    grid = []
    density = {}
    def count(value):
        value = max(0,int(value))
        if value not in density:
            density[value] = math.floor(inverse(Fraction(value,NANO))*10**7)
        return density[value]
    for cold,warm in zip(temp,temp[1:]):
        first = 1/warm
        bounds = square(first,1/cold if cold else None)
        correction = corrections(bounds)
        means = [math.ceil(NANO*(primitive(first)-primitive(first*(1-Fraction(index,100))))/(first*Fraction(index,100))) for index in range(1,101)]
        energy_upper = np.min(np.array(means)[:,None]+(100*correction+percentages-1)//percentages,axis=0)
        deficit = np.maximum(-NANO-energy_upper,ground-math.ceil(NANO*warm*Fraction(138629437,10**8)))
        grid.append([count(value) for value in deficit])
    result = dict(mode=mode,passed=True,mesh=mesh,beta_steps_per_unit=STEPS,beta_max=MAX_BETA,
                  endpoint_scale=NANO,rows=rows,scale=10**7,temp_edges=list(map(float,temp)),u_edges=list(map(float,couplings)),
                  cells=grid,ground=[count(value) for value in ground],lower_endpoint=float(-4*cost/(1+ground_square[1])),
                  upper_endpoint=float(4*cost/(1-ground_square[0])),free_upper_b20=float(upper_energy(Fraction(20))))
    target=OUTPUT/f'thermal_extension_{mode}.json'
    interim=target.with_suffix('.tmp')
    interim.write_text(json.dumps(result,separators=(',',':')),encoding='utf-8')
    interim.replace(target)
    print(mode,mesh,'temperature steps',len(grid),'energy interval at beta=20',rows[-1][:2])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Enclose the continuous centered Hubbard thermal certificate to zero temperature.')
    parser.add_argument('mode', choices=('smoke','full'))
    main(parser.parse_args().mode)
