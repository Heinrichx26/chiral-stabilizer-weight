import argparse
import json
import math
from pathlib import Path

import numpy as np
from mpmath import iv

from fixed_range_optimum import Model

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results' / 'energy'
COEFFICIENT_SCALE = 2**20
TRIG_SCALE = 2**25


def trig_table(side):
    iv.dps = 35
    centers = []
    for index in range(side):
        phase = 2 * iv.pi * index / side
        row = []
        for exact in (iv.sin(phase), iv.cos(phase)):
            integer = round(float(exact.mid)*TRIG_SCALE)
            assert abs(exact*TRIG_SCALE-integer).b < 1
            row.append(integer)
        centers.append(row)
    return np.asarray(centers, dtype=np.int64).T


def sample(model, integer, side, degrees=False):
    sine, cosine = trig_table(side)
    onsite, longitudinal, transverse, diagonal = model.split(integer)
    vectors = np.stack((transverse,longitudinal,diagonal))
    limit = int(abs(onsite) + np.max(np.abs(vectors).sum(axis=1)))
    radius = int(model.half.max())
    assert limit*max(1,radius)*TRIG_SCALE < 2**52
    component_error = math.sqrt(3)*limit/(COEFFICIENT_SCALE*TRIG_SCALE) + 1e-10
    error = [component_error, radius*component_error, radius*component_error]
    maximum, minimum = np.zeros(3), math.inf
    knots = []
    for start in range(0,side,32):
        horiz = np.arange(start,min(side,start+32))[:,None]
        vert = np.arange(side)[None,:]
        values = np.zeros((3,3,len(horiz),side),dtype=np.int64)
        values[0,1] = onsite*TRIG_SCALE
        for column, (hop_x,hop_y) in enumerate(model.half.astype(int)):
            phase = (hop_x*horiz+hop_y*vert)%side
            sin_grid,cos_grid = sine[phase],cosine[phase]
            values[0] += np.stack([transverse[column]*sin_grid,longitudinal[column]*cos_grid,diagonal[column]*sin_grid])
            derivative = np.stack([transverse[column]*cos_grid,-longitudinal[column]*sin_grid,diagonal[column]*cos_grid])
            values[1] += hop_x*derivative
            values[2] += hop_y*derivative
        if degrees:
            knots.append(values[0].transpose(1,2,0))
        norms = np.linalg.norm(values.astype(float)/(COEFFICIENT_SCALE*TRIG_SCALE), axis=1)
        maximum = np.maximum(maximum,norms.max(axis=(1,2)))
        minimum = min(minimum,norms[0].min())
    if degrees:
        return np.concatenate(knots), component_error
    taylor = 8*math.pi**2*radius**2/side**2 + 1e-14
    sup = (maximum+error)/math.sqrt(1-taylor)
    return math.sqrt((minimum-error[0])**2-taylor*sup[0]**2)-1e-9, (sup[1:]+1e-9).tolist()


def determinant(first,second,third):
    return (first[0]*(second[1]*third[2]-second[2]*third[1])
            + first[1]*(second[2]*third[0]-second[0]*third[2])
            + first[2]*(second[0]*third[1]-second[1]*third[0]))


def polyhedral_degree(points):
    knots = points.tolist()
    side = len(knots)
    ray = (137,71,1051)
    degree = 0
    for ix,iy in np.ndindex(side,side):
        a,b,c,d = knots[ix][iy],knots[(ix+1)%side][iy],knots[(ix+1)%side][(iy+1)%side],knots[ix][(iy+1)%side]
        for first,second,third in ((a,b,c),(a,c,d)):
            numerators = (determinant(ray,second,third),determinant(first,ray,third),determinant(first,second,ray))
            assert all(value != 0 for value in numerators)
            orientation = determinant(first,second,third)
            if orientation and all(value*orientation>0 for value in numerators):
                degree += 1 if orientation>0 else -1
    return degree


def run(mode):
    side = 128 if mode=='smoke' else 1024
    summary = json.loads((RESULTS/'fixed_range_summary_full.json').read_text())
    rows = []
    for source in summary['rows']:
        model = Model(source['range'])
        integer = np.rint(COEFFICIENT_SCALE*np.asarray(source['parameters'])).astype(np.int64)
        gap, velocities = sample(model,integer,side)
        knots, error = sample(model,integer,32,True)
        margin = gap-sum(velocities)*2*math.pi/32-error
        assert margin>0
        degree = polyhedral_degree(knots)
        assert abs(degree)==1
        onsite, longitudinal, transverse, diagonal = model.split(integer)
        assert abs(onsite)<np.max(np.abs(transverse)+np.abs(longitudinal))/2
        weight = model.bond_weight(integer)/COEFFICIENT_SCALE
        mean_square_numerator = 2*int(onsite)**2+sum(int(value)**2 for value in integer[1:])
        mean_upper = math.sqrt(mean_square_numerator/2)/COEFFICIENT_SCALE + 1e-10
        cost = (mean_upper-weight)/2
        upper = cost*math.prod(velocities)/gap**3+1e-10
        rows.append({'range':source['range'],'grid':side,'gap_floor':gap,'velocity_ceilings':velocities,
                     'cost_ceiling':cost,'degree':degree,'homotopy_margin':margin,'coefficient_ceiling':upper,
                     'electron_ceiling':2*upper,'coefficient_units':1/COEFFICIENT_SCALE,'integer_parameters':integer.tolist()})
        print(source['range'],degree,round(upper,8),round(upper/summary['universal_lower'],5))
    (RESULTS/f'short_range_certificate_{mode}.json').write_text(json.dumps({'mode':mode,'rows':rows},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('smoke','full'))
    run(parser.parse_args().mode)
