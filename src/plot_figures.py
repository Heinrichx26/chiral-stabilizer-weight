import argparse
import json
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results' / 'energy'
INK, TEAL, RUST, VIOLET = '#242c35', '#006d77', '#ad4927', '#635184'


def load(stem, mode):
    return json.loads((RESULTS / f'{stem}_{mode}.json').read_text(encoding='utf8'))


def panel(axis, letter):
    axis.text(-.02, 1.055, letter, transform=axis.transAxes, ha='right', va='bottom',
              fontsize=9, fontweight='bold', color=INK)


def save(figure, folder, stem, title):
    figure.savefig(folder / f'{stem}.pdf', dpi=450, metadata={'Title': title, 'CreationDate': None, 'ModDate': None})
    figure.savefig(folder / f'{stem}.svg', dpi=450, metadata={'Date': None})
    plt.close(figure)


LIGHT, MIST = '#d7e8e6', '#f2ece4'


def clean(axis):
    axis.spines[['top', 'right']].set_visible(False)
    axis.tick_params(length=2.3, pad=1.6)


def tag(figure, axis, letter, dx=-.012):
    box = axis.get_position()
    figure.text(box.x0 + dx, box.y1 + .03, letter, ha='right', va='bottom', fontsize=9, fontweight='bold', color=INK)


def lattice_sketch(axis, chiral):
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    axis.set(xlim=(-.75, 3.75), ylim=(-.75, 3.75), aspect='equal')
    axis.axis('off')
    sites = [(x, y) for x in range(4) for y in range(4)]
    if chiral:
        axis.add_patch(FancyBboxPatch((-.38, -.38), 3.76, 3.76, boxstyle='round,pad=0,rounding_size=.45',
                                      facecolor=LIGHT, edgecolor='none', zorder=0))
        for x in range(4):
            axis.plot([x, x], [0, 3], color=TEAL, lw=.55, alpha=.45, zorder=1)
            axis.plot([0, 3], [x, x], color=TEAL, lw=.55, alpha=.45, zorder=1)
        for x, y in sites:
            axis.plot(x, y, 'o', ms=3.1, color=TEAL, mec='white', mew=.4, zorder=3)
        corners = [(-.55, -.55), (3.55, -.55), (3.55, 3.55), (-.55, 3.55)]
        for k in range(4):
            start, end = corners[k], corners[(k + 1) % 4]
            mid = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
            axis.plot([start[0], end[0]], [start[1], end[1]], color=TEAL, lw=1.15, solid_capstyle='round', zorder=2)
            axis.add_patch(FancyArrowPatch((start[0] * .52 + end[0] * .48, start[1] * .52 + end[1] * .48), mid,
                                           arrowstyle='-|>,head_length=3.6,head_width=2.2', color=TEAL, lw=1.15,
                                           mutation_scale=1, zorder=4))
    else:
        axis.add_patch(FancyBboxPatch((-.38, -.38), 3.76, 3.76, boxstyle='round,pad=0,rounding_size=.45',
                                      facecolor=MIST, edgecolor='none', zorder=0))
        for x, y in sites:
            axis.plot([x - .22, x + .22], [y, y], color=RUST, lw=1.3, solid_capstyle='round', zorder=2)
            axis.plot([x - .22, x + .22], [y, y], 'o', ms=3.3, color=RUST, mec='white', mew=.4, zorder=3)


def phase_figure(mode, folder):
    data = load('phase_comparison', mode)
    paths = data['paths']
    angles = [row['angle_degrees'] for row in paths]
    floor = data['universal_floor']
    figure = plt.figure(figsize=(3.37, 2.72))
    atomic = figure.add_axes([.035, .63, .26, .33])
    chern = figure.add_axes([.335, .63, .26, .33])
    ladder = figure.add_axes([.655, .63, .17, .33])
    bands = figure.add_axes([.145, .125, .825, .37])
    lattice_sketch(atomic, False)
    lattice_sketch(chern, True)
    atomic.text(1.5, -1.0, 'Majorana dimers', ha='center', va='top', fontsize=7.6, color=RUST)
    chern.text(1.5, -1.0, 'Chern band', ha='center', va='top', fontsize=7.6, color=TEAL)
    ladder.axis('off')
    ladder.set(xlim=(0, 1), ylim=(-.12, 1.12))
    ladder.plot([.0, .55], [.18, .18], color=TEAL, lw=1.5, solid_capstyle='butt')
    ladder.plot([.0, .55], [.82, .82], color=RUST, lw=1.5, solid_capstyle='butt')
    ladder.annotate('', xy=(.275, .79), xytext=(.275, .21),
                    arrowprops=dict(arrowstyle='<|-|>,head_length=.32,head_width=.16', color=INK, lw=.7, shrinkA=0, shrinkB=0))
    ladder.text(.33, .5, r'$gV$', va='center', fontsize=8.4)
    ladder.text(.62, .82, r'$E_{\rm stab}$', va='center', fontsize=8.2, color=RUST)
    ladder.text(.62, .18, r'$E_0$', va='center', fontsize=8.2, color=TEAL)
    clean(bands)
    bands.set(ylim=(-.04, .82), yticks=[0, .2, .4, .6, .8])
    bands.axhspan(-.04, floor, color='#ececec', lw=0, zorder=0)
    bands.axhline(floor, color=INK, lw=.7, ls=(0, (3, 2)), zorder=1)
    bands.plot(angles, [row['chern'] for row in paths], color=TEAL, lw=1.6, zorder=3)
    bands.plot(angles, [row['trivial'] for row in paths], color=RUST, lw=1.6, zorder=3)
    bands.plot(0, 0, 'o', ms=3.6, color=RUST, mec='white', mew=.5, clip_on=False, zorder=4)
    bands.text(1.2, .675, r'$|C_{\rm el}|=1$', color=TEAL, fontsize=7.8)
    bands.text(21.0, .275, r'$C_{\rm el}=0$', color=RUST, fontsize=7.8)
    bands.text(29.4, .02, r'excluded for $|C_{\rm el}|=1$', color='#5d646b', fontsize=7, ha='right')
    bands.set(xlim=(0, 30), xticks=[0, 10, 20, 30], xlabel=r'Onsite orbital rotation $\theta$ (deg)', ylabel=r'$g/J$')
    figure.text(.01, .975, '(a)', ha='left', va='top', fontsize=9, fontweight='bold', color=INK)
    figure.text(.01, .53, '(b)', ha='left', va='top', fontsize=9, fontweight='bold', color=INK)
    save(figure, folder, 'phase_pair', 'Stabilizer energy cost of Chern and trivial bands at matched band scales')


def spectral_figure(mode, folder):
    record = load('spectral_weight', mode)
    rates = record['binomial_rates']
    window = record['honeycomb']['finite_edge']
    figure = plt.figure(figsize=(7.0, 1.55))
    sketch = figure.add_axes([.035, .25, .25, .64])
    rate = figure.add_axes([.39, .25, .25, .64])
    probability = figure.add_axes([.735, .25, .245, .64])
    energy = np.linspace(-3.0, 3.4, 400)
    density = np.exp(-(energy - 1.0) ** 2 / 1.5)
    edge = -.55
    sketch.axvspan(-2.6, edge, color='#ececec', lw=0, zorder=0)
    sketch.fill_between(energy, density, color=LIGHT, lw=0, zorder=1)
    sketch.fill_between(energy, density, where=energy <= edge, color=TEAL, lw=0, alpha=.85, zorder=2)
    sketch.plot(energy, density, color=TEAL, lw=1.2, zorder=3)
    sketch.plot([-2.6, -2.6], [0, 1.18], color=INK, lw=.8, zorder=3)
    sketch.plot([.45, .45], [0, 1.18], color=RUST, lw=.95, ls=(0, (3, 2)), zorder=3)
    sketch.annotate('', xy=(edge, .9), xytext=(.45, .9),
                    arrowprops=dict(arrowstyle='<|-|>,head_length=.3,head_width=.14', color=INK, lw=.65, shrinkA=0, shrinkB=0))
    sketch.text(-.05, .94, r'$\delta$', ha='center', va='bottom', fontsize=8.4)
    sketch.text(-2.6, 1.2, r'$E_0$', ha='center', va='bottom', fontsize=8.2)
    sketch.text(.45, 1.2, r'$E_{\rm stab}$', ha='center', va='bottom', fontsize=8.2, color=RUST)
    sketch.annotate(r'$\leq e^{-\delta^2/2BD}$', xy=(-.85, .1), xytext=(-1.58, .62), ha='center', fontsize=8.2, color=TEAL,
                    arrowprops=dict(arrowstyle='-', color=TEAL, lw=.6, shrinkA=1, shrinkB=0))
    sketch.set(xlim=(-3.0, 3.4), ylim=(0, 1.42), xticks=[], yticks=[])
    sketch.spines[['top', 'right', 'left']].set_visible(False)
    sketch.set_xlabel('Energy', labelpad=4)
    sketch.set_ylabel(r'Weight of $\sigma$', labelpad=3)
    clean(rate)
    us = np.array([row['deficit'] for row in rates])
    vals = np.array([row['binomial'] / row['deficit'] ** 2 for row in rates])
    rate.axhspan(.40, .5, color='#ececec', lw=0, zorder=0)
    rate.axhline(.5, color=INK, lw=.7, ls=(0, (3, 2)), zorder=1)
    rate.plot(us, vals, color=TEAL, lw=1.6, zorder=3)
    rate.set(xlim=(0, .4), ylim=(.4, .9), xticks=[0, .1, .2, .3, .4], xticklabels=['0', '0.1', '0.2', '0.3', '0.4'],
             yticks=[.4, .5, .6, .7, .8, .9], yticklabels=['', '0.5', '', '0.7', '', '0.9'],
             xlabel=r'Deficit per spin $u$', ylabel=r'$I(u)/u^2$')
    rate.text(.012, .418, 'excluded by Eq. (1)', color='#5d646b', fontsize=7)
    rate.text(.2, .655, 'product state', color=TEAL, fontsize=7.8, ha='right')
    clean(probability)
    spins = np.array([row['spins'] for row in window])
    weights = np.array([row['weight_upper'] for row in window])
    grid = np.linspace(0, 1600, 200)
    probability.semilogy(grid, np.exp(-9 * grid / 1820), color=RUST, lw=.8, alpha=.55, zorder=2)
    probability.semilogy(spins, weights, 'o', ms=3.4, color=RUST, mfc='white', mew=.8, zorder=3)
    probability.set(xlim=(0, 1600), ylim=(2e-4, 1.4), xticks=[0, 400, 800, 1200, 1600], yticks=[1, 1e-1, 1e-2, 1e-3],
                    xlabel=r'Spins $N_s$', ylabel='Weight bound')
    probability.minorticks_off()
    probability.text(1560, .25, r'$e^{-9N_s/1820}$', color=RUST, fontsize=8.2, ha='right')
    tag(figure, sketch, '(a)', dx=-.008)
    tag(figure, rate, '(b)', dx=-.055)
    tag(figure, probability, '(c)', dx=-.055)
    save(figure, folder, 'spectral_window', 'Low-energy spectral weight and optimal quadratic coefficient')


def local_exponents(mode):
    pairs = load('range_comparison', mode)['pairs']
    middle, local = [], {'axial': [], 'two': []}
    for left, right in zip(pairs, pairs[1:]):
        step = np.log(right['target']/left['target'])
        middle.append(np.sqrt(left['target']*right['target']))
        for name in local:
            local[name].append(np.log(right[name]['y']/left[name]['y'])/step)
    return middle, local


def bands_figure(mode, folder):
    coefficient = load('coefficient_map', mode)
    optimized = load('short_range_certificate', mode)['rows']
    middle, local = local_exponents(mode)
    figure = plt.figure(figsize=(3.37, 2.8))
    top = figure.add_axes([.165, .835, .8, .1])
    exponent = figure.add_axes([.165, .475, .8, .34])
    coefficients = figure.add_axes([.165, .13, .8, .18])
    grid = np.logspace(-9.6, -1.4, 200)
    top.axhline(3, color=VIOLET, lw=1.5)
    top.text(1.2e-9, 3.06, r'Range growing as $1/x$', color=VIOLET, va='bottom', fontsize=7.8)
    top.set(xscale='log', xlim=(2.5e-10, .04), ylim=(2.9, 3.2), yticks=[3], yticklabels=['3'])
    top.set_xticks([1e-9, 1e-7, 1e-5, 1e-3])
    top.set_xticks([], minor=True)
    top.tick_params(axis='x', length=0, labelbottom=False)
    top.spines[['top', 'right', 'bottom']].set_visible(False)
    exponent.plot(grid, 1.5-.75/(1+np.log(1/grid)), color=RUST, lw=.85, ls=(0, (3, 2)))
    exponent.axhline(4/3, color=TEAL, lw=.85, ls=(0, (3, 2)))
    exponent.plot(middle, local['two'], 'D', ms=3.8, mfc='white', mec=RUST, mew=.9)
    exponent.plot(middle, local['axial'], 'o', ms=3.8, color=TEAL, mec='white', mew=.45)
    exponent.text(1.2e-9, 1.535, 'Fixed range $R\\geq2$', color=RUST, va='bottom', fontsize=7.8)
    exponent.text(1.2e-9, 1.31, 'Range one', color=TEAL, va='top', fontsize=7.8)
    exponent.set(xscale='log', xlim=(2.5e-10, .04), ylim=(1.24, 1.62), yticks=[4/3, 1.5],
                 yticklabels=['4/3', '3/2'], xticks=[1e-9, 1e-7, 1e-5, 1e-3],
                 xlabel=r'Gap ratio $x$')
    exponent.set_xticks([], minor=True)
    exponent.spines[['top', 'right']].set_visible(False)
    mark = dict(color=INK, lw=.75, clip_on=False, transform=figure.transFigure)
    for height in (.817, .833):
        figure.add_artist(plt.Line2D([.152, .178], [height-.006, height+.006], **mark))
    figure.text(.035, .7, 'Logarithmic slope', rotation=90, ha='center', va='center', fontsize=8.5)
    panel(top, '(a)')
    floor = 2*coefficient['universal_lower']
    coefficients.axhspan(0, floor, color='#eae8e3', lw=0)
    coefficients.axhline(floor, color=INK, lw=.8)
    coefficients.plot([row['range'] for row in optimized], [row['electron_ceiling'] for row in optimized], 's-',
                      ms=4.2, color=TEAL, markeredgewidth=.55, markeredgecolor='white', lw=1.2, zorder=4)
    coefficients.text(3.02, floor+.02, 'Lower bound', va='bottom', ha='right', fontsize=7.4)
    coefficients.text(1.12, .25, 'Explicit bands', color=TEAL, va='center', fontsize=7.4)
    coefficients.set(xlim=(.85, 3.15), ylim=(.06, .43), yticks=[.1, .2, .3, .4], xticks=[1, 2, 3],
                     xlabel=r'Hopping range $R$', ylabel=r'$K_{\rm el}$ bound')
    coefficients.spines[['top', 'right']].set_visible(False)
    panel(coefficients, '(b)')
    save(figure, folder, 'scaling', 'Locality hierarchy of the stabilizer energy cost')


def ladder_figure(mode, folder):
    models = load('projector_bands', mode)['models']
    constant = load('chern_constant', mode)
    geometry = load('geometry_resources', mode)
    floors = {row['model']: row for row in constant['benchmark_models']}
    figure, comparison = plt.subplots(figsize=(3.6, 2.0))
    figure.subplots_adjust(left=.3, right=.97, bottom=.22, top=.86)
    rows = np.arange(5)[::-1]
    for record, offset, color, marker, name in zip(models, (.13, -.13), (TEAL, RUST), ('o', 'D'), ('Square', 'Honeycomb')):
        metric = geometry['intervals']['metric_floor'] if record['model']=='square' else record['metric_floor']
        floor = floors[record['model']]
        values = [record['physical_cost'], record['flat_floor'], metric, floor['intracell_matching_floor'], floor['new_floor']]
        comparison.hlines(rows+offset, 0, values, color=color, alpha=.27, lw=.85)
        comparison.plot(values, rows+offset, marker, ms=4, mfc=color if marker=='o' else 'white',
                        mec=color, mew=.9, label=name, zorder=3)
    comparison.set(xlim=(0,.73), ylim=(-.35,4.4), xticks=[0,.2,.4,.6], yticks=rows,
                   yticklabels=['Matching','Fixed projector','Quantum metric','Chern, intracell','Chern, general'],
                   xlabel=r'$g$ per cell $(J)$')
    comparison.tick_params(axis='y', length=0)
    comparison.spines[['left','right','top']].set_visible(False)
    comparison.legend(loc='lower center', bbox_to_anchor=(.4,1.0), ncol=2, borderaxespad=0, columnspacing=.8)
    save(figure, folder, 'ladder', 'Matching excess and lower bounds for two Chern insulators')


def hubbard_figure(mode, folder):
    thermal = load('thermal_natural_noise', mode)
    optimized = load('covariance_distance', mode)['rows']
    figure, noise = plt.subplots(figsize=(3.37, 1.95))
    figure.subplots_adjust(left=.14, right=.97, bottom=.22, top=.83)
    for series, marker, color, shift, label in ((thermal['rows'], 'o', TEAL, .967, 'Natural orbitals'),
                                                 (optimized, 's', RUST, 1.045, 'Optimized witness')):
        coordinates, scores, limits = [], [], []
        for row in sorted(series,key=lambda record: 1/record['beta']):
            coordinates.append(shift/row['beta'])
            scores.append(row.get('exact_gates_per_cell', row.get('lower')))
            shot = next(value for value in row['readout'] if value.get('shots_per_setting_per_batch',value.get('shots_per_setting'))==500)
            limits.append(shot.get('first_lower_per_cell',shot.get('lower_per_cell')))
        noise.plot(coordinates,scores,marker=marker,ls='-' if marker=='o' else 'none', color=color, ms=4.2,
                   lw=.9, mfc=color, mec=color, mew=.7,label=label)
        noise.vlines(coordinates, limits, scores, lw=1.0, color=color, alpha=.55,zorder=1)
        noise.plot(coordinates,limits,linestyle='none',marker=marker,color=color,mfc='white', mew=.9,ms=4.2)
    noise.set(xscale='log', xlim=(.08, 2.4), ylim=(-.035, 1.12), xticks=[.1, .2, .5, 1, 2],
              xticklabels=['0.1', '0.2', '0.5', '1', '2'], yticks=[0,.25,.5,.75,1], xlabel=r'$k_{\rm B}T/J$',
              ylabel='Gates per cell')
    noise.set_xticks([],minor=True)
    noise.spines[['top', 'right']].set_visible(False)
    noise.legend(loc='lower center', bbox_to_anchor=(.5, 1.03), ncol=2, columnspacing=1.2,
                 borderaxespad=0, fontsize=7.5)
    save(figure, folder, 'certificate', 'Thermal natural-orbital and optimized resource certificates')


def bulk_figure(mode, folder):
    thermal = load('hubbard_variation', mode)
    figure, axis = plt.subplots(figsize=(3.6,2.27))
    figure.subplots_adjust(left=.145, right=.81, bottom=.22, top=.96)
    palette = LinearSegmentedColormap.from_list('thermal', ['#faf9f3','#b3d6d2','#398a89','#133f50'])
    colors = axis.pcolormesh(thermal['u_edges'],thermal['temp_edges'], np.asarray(thermal['density']),
                             cmap=palette,vmin=0,vmax=.85, shading='flat',edgecolors='none',antialiased=False,rasterized=True)
    axis.plot([thermal['mass_closure'][-1]],[.03],'^', mfc='white',mec=INK, mew=.7,ms=4.4,clip_on=False,zorder=5)
    axis.plot([2],[.2],'o', mfc='white',mec=INK, mew=.7,ms=4.)
    axis.set(xlabel=r'$U/J$',ylabel=r'$k_{\rm B}T/J$',xticks=[-3,-2,-1,0,1,2,3,4],ylim=(0,1.0),yticks=[0,.2,.4,.6,.8,1.0])
    color = figure.colorbar(colors, cax=figure.add_axes([.835,.22,.029,.74]), ticks=[0,.2,.4,.6,.8])
    color.ax.set_ylabel('Gates per cell', fontsize=8)
    save(figure,folder,'bulk_thermal','Bulk gate-density certificate from Hubbard free energies')


def processor_figure(mode, folder):
    profiles = load('honeycomb_gap', mode)['profiles']
    ion = load('experimental_magic', mode)['ion']
    figure = plt.figure(figsize=(3.37, 2.42))
    bulk = figure.add_axes([.18, .53, .77, .40])
    for exchange, color, style, vertical in [('0', TEAL, '-', 8), ('1/10', RUST, '--', 8)]:
        rows = [row for row in profiles if row['exchange'] == exchange]
        corners = [float(Fraction(row['corner'])) for row in rows]
        floors = [float(Fraction(row['floor'])) for row in rows]
        bulk.plot(corners, floors, color=color, lw=1.5, ls=style)
        bulk.annotate(r'$\lambda=0$' if exchange == '0' else r'$\lambda=0.1J$',
                      (corners[0], floors[0]), xytext=(5, vertical), textcoords='offset points',
                      color=color, fontsize=7.5, va='center')
    bulk.set(xlim=(0,.25), ylim=(.115,.385), xticks=[0,.1,.2,.25], yticks=[.15,.25,.35],
             xlabel=r'Three-spin coupling $|\kappa|/J$', ylabel=r'Cost bound $g_{\rm sp}/J$')
    bulk.spines[['top','right']].set_visible(False)
    measured = figure.add_axes([.18, .18, .77, .16])
    lower, estimate, ceiling = ion['allocation_free_lower'], ion['observed_sum'], ion['threshold']
    measured.axvline(ceiling, color=INK, ls=(0,(2.4,2)), lw=.85)
    measured.hlines(.42, lower, estimate, color=TEAL, lw=1.3)
    measured.vlines(lower, .3, .54, color=TEAL, lw=.9)
    measured.plot(estimate,.42,'o',color=TEAL,ms=4.2)
    measured.text(ceiling-.05,.86,'Ceiling',ha='right',va='center',fontsize=7.4)
    measured.text(estimate,.86,'22 ions',ha='center',va='center',fontsize=7.4)
    measured.set(xlim=(9.25,14.15),ylim=(0,1),xticks=[10,11,12,13,14],yticks=[],
                 xlabel=r'Bond sum $\sum_\alpha |S_\alpha|$')
    measured.spines[['top','left','right']].set_visible(False)
    figure.text(.035,.94,'(a)',fontweight='bold',fontsize=9)
    figure.text(.035,.32,'(b)',fontweight='bold',fontsize=9)
    save(figure, folder, 'processor', 'Honeycomb energy bounds and a finite-sample magic witness')


def main(mode):
    plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],'mathtext.fontset':'stix',
                         'font.size':8.4,'axes.linewidth':.55,'axes.labelpad':2,'xtick.labelsize':7.6,
                         'ytick.labelsize':7.6,'axes.edgecolor':INK,'text.color':INK,'axes.labelcolor':INK,
                         'xtick.direction':'out','ytick.direction':'out','xtick.major.width':.55,'ytick.major.width':.55,
                         'xtick.major.size':2.3,'ytick.major.size':2.3,'legend.frameon':False,'legend.fontsize':7.8,
                         'legend.handletextpad':.35,'legend.handlelength':1.25,'pdf.fonttype':42,'svg.fonttype':'none',
                         'svg.hashsalt':'chern-geometric-cost'})
    folder = RESULTS/'figure_smoke' if mode=='smoke' else ROOT/'article'/'figures'
    folder.mkdir(exist_ok=True,parents=True)
    phase_figure(mode,folder)
    spectral_figure(mode,folder)
    bands_figure(mode,folder)
    ladder_figure(mode,folder)
    hubbard_figure(mode,folder)
    bulk_figure(mode,folder)
    processor_figure(mode,folder)
    print(f'{mode}: seven figure PDFs and editable SVGs written')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Draw the Letter figures using saved numerical records.')
    parser.add_argument('mode',choices=('smoke','full'))
    main(parser.parse_args().mode)







