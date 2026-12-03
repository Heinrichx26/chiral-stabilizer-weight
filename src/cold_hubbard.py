import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

from centered_hubbard import UNIT, mode_envelope, certified_margin, interval_inputs, temperature_samples


OUTPUT=Path(__file__).resolve().parents[1]/'results'/'energy'


def main(mode):
    if mode=='full':
        assert json.loads((OUTPUT/'cold_hubbard_smoke.json').read_text())['passed']
    thermal=json.loads((OUTPUT/f'thermal_cert_{mode}.json').read_text())
    bulk=json.loads((OUTPUT/f'band_mass_{mode}.json').read_text())
    geometry=json.loads((OUTPUT/f'geometry_resources_{mode}.json').read_text())
    warm=json.loads((OUTPUT/f'centered_hubbard_{mode}.json').read_text())
    moment=[Fraction(str(value)) for value in geometry['intervals']['moment']]
    minimum=0 if moment[0]<=0<=moment[1] else min(value**2 for value in moment)
    maximum=max(value**2 for value in moment)
    cost=Fraction(bulk['mass_one_cost_micro'][0],10**6)
    inverse=mode_envelope(thermal)
    logfour=Fraction(138629437,10**8)
    assert logfour>math.log(4)
    resolution=5 if mode=='smoke' else 100
    warm_temperatures=[1/Fraction(str(entry)) for entry in reversed(warm['beta_edges'])]
    edges=[Fraction(index,5*resolution) for index in range(resolution+1)] + warm_temperatures[1:]
    steps=2 if mode=='smoke' else 20
    coupling_edges=[Fraction(index,steps) for index in range(-7*steps//2,7*steps//2+1)]
    cold_energy=Fraction(thermal['rows'][-1]['energy_interval_nano'][1],10**9)
    cold_moment=[Fraction(value) for value in thermal['rows'][-1]['magnetization_interval']]
    drift=Fraction(135,10000)
    cold_low,cold_high=cold_moment[0]-drift,cold_moment[1]+drift
    cold_square_min=0 if cold_low<=0<=cold_high else min(cold_low**2,cold_high**2)
    cold_square_max=min(1,max(cold_low**2,cold_high**2))
    _,_,_,chords=interval_inputs(Fraction(5),Fraction(5),*temperature_samples(thermal))
    inputs=cold_square_min,cold_square_max,cold_energy,chords
    def lower(left,right):
        return cost-max(0,right*(1-minimum),-left*(1+maximum))/4
    ground=[max(0,math.floor(inverse(max(0,lower(left,right)))*UNIT)) for left,right in zip(coupling_edges,coupling_edges[1:])]
    records=[]
    inherited=[math.floor(inverse(certified_margin(inputs,left,right))*UNIT) for left,right in zip(coupling_edges,coupling_edges[1:])]
    for index,high in enumerate(edges[1:]):
        floors=[math.floor(inverse(max(0,lower(left,right)-high*logfour))*UNIT) for left,right in zip(coupling_edges,coupling_edges[1:])]
        if high<=Fraction(1,5):
            floors=list(map(max,floors,inherited))
        else:
            extra=warm['gate_density_floor'][-1-(index-resolution)]
            offset=int((Fraction(-2)-coupling_edges[0])*steps)
            floors[offset:offset+len(extra)]=map(max,floors[offset:offset+len(extra)],extra)
        records.append(floors)
    result=dict(mode=mode,passed=True,scale=UNIT,temp_edges=list(map(float,edges)),u_edges=list(map(float,coupling_edges)),
                cells=records,ground=ground,lower_endpoint=float(-4*cost/(1+maximum)),upper_endpoint=float(4*cost/(1-minimum)))
    assert result['lower_endpoint']<-1 and result['upper_endpoint']>2
    (OUTPUT/f'cold_hubbard_{mode}.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(mode,'zero-temperature open U interval',result['lower_endpoint'],result['upper_endpoint'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Certify energy and preparation at zero temperature and on low-temperature rectangles.')
    parser.add_argument('mode',choices=('smoke','full'))
    main(parser.parse_args().mode)
