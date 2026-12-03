import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from mpmath import iv

from texture_finite import DENOMINATOR


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results' / 'energy'


@lru_cache(None)
def transform_plan(side):
    stages = side.bit_length() - 1
    assert 2**stages == side and stages <= 14
    reverse = np.array([int(f'{index:0{stages}b}'[::-1], 2) for index in range(side)])
    iv.dps = 32
    roots = np.exp(2j*np.pi*np.arange(side//2)/side)
    for index, value in enumerate(roots):
        angle = 2*iv.pi*index/side
        for approximation, exact in ((value.real, iv.cos(angle)), (value.imag, iv.sin(angle))):
            assert float(abs(iv.mpf(float(approximation))-exact).b) < 8e-16
    return reverse, roots


def fourier_rows(coefficients, side):
    reverse, roots = transform_plan(side)
    work = np.ascontiguousarray(coefficients[:, reverse])
    for width in (2**power for power in range(1, side.bit_length())):
        half = width//2
        groups = work.reshape(work.shape[0], -1, width)
        first = groups[:, :, :half].copy()
        second = groups[:, :, half:] * roots[::side//width]
        groups[:, :, :half] = first + second
        groups[:, :, half:] = first - second
    return work


def grid_extreme(kernel, radius, side, minimum):
    offsets = np.arange(-radius, radius+1) % side
    slabs = []
    for component in kernel:
        inputs = np.zeros((len(offsets), side), complex)
        inputs[:, offsets] = component.T
        slabs.append(fourier_rows(inputs, side))
    value = float('inf') if minimum else 0.
    for start in range(0, side, 32):
        stop = min(side, start+32)
        square = np.zeros((stop-start,side))
        for slab in slabs:
            inputs = np.zeros((stop-start,side), complex)
            inputs[:, offsets] = slab[:,start:stop].T
            out = fourier_rows(inputs, side)
            assert np.max(np.abs(out.imag)) < 2e-11*max(1.,float(np.max(np.abs(out.real))))
            square += out.real**2
        value = min(value, float(square.min())) if minimum else max(value, float(square.max()))
    return math.sqrt(value)


def ceil9(value):
    return (math.ceil(value*1e9)+1)/1e9


def floor9(value):
    return (math.floor(value*1e9)-1)/1e9


def enclosure(numbers, model, oversampling):
    radius = model['chebyshev_range']
    side = 2**math.ceil(math.log2(radius*oversampling))
    frequencies = np.arange(-radius, radius+1)
    kernel = numbers.astype(complex) / DENOMINATOR
    kernel[[0,2]] *= 1j
    gap_grid = grid_extreme(kernel, radius, side, True)
    speed_grid = 0.
    for wave in (frequencies[:,None], frequencies[None,:]):
        speed_grid = max(speed_grid,grid_extreme(kernel*(1j*wave),radius,side,False))
    mass = float(np.abs(kernel).sum())
    gap_error = 1e-10 * max(1.,mass)
    speed_error = 1e-10 * max(1.,radius*mass)
    curvature = (355*radius/(113*side))**2
    residual = model['squared_dispersion_uniform_residual'].split('/')
    residual = int(residual[0])/int(residual[1]) + 1e-13
    gap = [max(model['gap_lower'],floor9(math.sqrt(max(0,(gap_grid-gap_error)**2-8*curvature*residual)))),ceil9(gap_grid+gap_error)]
    speed = [floor9(speed_grid-speed_error),min(model['velocity_certified_upper'],ceil9((speed_grid+speed_error)/(1-2*curvature)))]
    cost = model['excess_certified_interval']
    assert 0 < gap[0] <= gap[1] and 0 < speed[0] <= speed[1]
    assert gap[1]/gap[0]<1.03 and speed[1]/speed[0]<1.022
    return dict(width=model['width'], box_range=radius, mesh=side, gap_grid=gap_grid, speed_grid=speed_grid,
                gap=gap,speed=speed,cost=cost,x=[floor9(gap[0]/speed[1]),ceil9(gap[1]/speed[0])],
                y=[floor9(cost[0]/speed[1]),ceil9(cost[1]/speed[0])])


def main(mode):
    if mode=='full':
        assert json.loads((OUTPUT/'band_coordinates_smoke.json').read_text())['passed']
    archive = ROOT/'data'/'energy'/f'finite_coefficients_{mode}.npz'
    rows = json.loads((OUTPUT/f'finite_{mode}.json').read_text())['rows']
    with np.load(archive) as coefficients:
        results = [enclosure(coefficients[f'model_{index}'], row, 32) for index,row in enumerate(rows)]
    if mode=='smoke':
        rng = np.random.default_rng(81)
        values = rng.normal(size=(3,128)) + 1j*rng.normal(size=(3,128))
        assert np.max(abs(fourier_rows(values,128)-np.fft.ifft(values,axis=1)*128))<2e-13
    result = dict(mode=mode,passed=True,rows=results)
    (OUTPUT/f'band_coordinates_{mode}.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(mode,'finite bands',len(results),'largest relative width',max(row['speed'][1]/row['speed'][0]-1 for row in results))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Enclose the true gap and Bloch derivative maximum on finite-range bands.')
    parser.add_argument('mode',choices=('smoke','full'))
    main(parser.parse_args().mode)
