import math

import networkx as nx
import numpy as np

from gaussian_chern import PAULI_X, PAULI_Y, PAULI_Z


def projector_block(horizontal, vertical, mass, orientation, kind):
    zero = np.zeros_like(horizontal)
    if kind == 'internal':
        angle = 1.9 * np.sin(horizontal) + .45 * np.sin(3 * horizontal) + .13 * np.sin(5 * horizontal)
        rate = 1.9 * np.cos(horizontal) + 1.35 * np.cos(3 * horizontal) + .65 * np.cos(5 * horizontal)
        field = [zero, np.cos(angle), np.sin(angle)]
        derivatives = [[zero, -rate * np.sin(angle), rate * np.cos(angle)], [zero] * 3]
    elif kind == 'atomic':
        field = [zero, 1 + zero, zero]
        derivatives = [[zero] * 3] * 2
    else:
        field = [np.sin(horizontal), np.cos(horizontal) + np.cos(vertical) - mass, orientation * np.sin(vertical)]
        derivatives = [[np.cos(horizontal), -np.sin(horizontal), zero], [zero, -np.sin(vertical), orientation * np.cos(vertical)]]
    energy = np.linalg.norm(field, axis=0)
    direction = np.array(field) / energy
    paulis = (PAULI_X, PAULI_Y, PAULI_Z)

    def matrix(vector):
        return -.5 * sum(component[..., None, None] * pauli for component, pauli in zip(vector, paulis))

    matrices = [np.eye(2) / 2 + matrix(direction)]
    for derivative in derivatives:
        tangent = (derivative - direction * np.sum(direction * derivative, axis=0)) / energy
        matrices.append(matrix(tangent))
    return matrices


def model(horizontal, vertical, name):
    sectors = {'onsite': ['band'], 'shifted': ['band'], 'multiband': ['band', 'atomic'],
               'opposite': ['band', 'reverse'], 'charge_three': ['band'] * 3,
               'atomic': ['atomic'], 'internal': ['band', 'internal'],
               'moving_mixture': ['band', 'atomic'], 'negative': ['reverse']}[name]
    size = 2 * len(sectors)
    blocks = [np.zeros((*horizontal.shape, size, size), dtype=complex) for _ in range(3)]
    for slot, sector in enumerate(sectors):
        section = slice(2 * slot, 2 * slot + 2)
        pieces = projector_block(horizontal, vertical, 1.55 if name == 'shifted' else 1.0,
                                 -1 if sector == 'reverse' else 1, sector)
        for block, piece in zip(blocks, pieces):
            block[..., section, section] = piece
    if size > 2 and name != 'internal':
        orthogonal = np.eye(size)
        for slot in range(2, size):
            angle = .18 + .03 * slot
            rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
            orthogonal[:, [slot - 1, slot]] = orthogonal[:, [slot - 1, slot]] @ rotation
        blocks = [orthogonal @ block @ orthogonal.T for block in blocks]
    elif name == 'internal':
        orthogonal = np.eye(size)
        angle = .43
        rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        for pair in ([0, 3], [1, 2]):
            orthogonal[:, pair] = orthogonal[:, pair] @ rotation
        blocks = [orthogonal @ block @ orthogonal.T for block in blocks]
    shifts = np.zeros((size, 2), dtype=int)
    if name not in ('onsite', 'internal'):
        for slot in range(1, size, 2):
            shifts[slot] = [1 + slot % 3, -1 - slot // 3]
    phases = np.exp(1j * (horizontal[..., None] * shifts[:, 0] + vertical[..., None] * shifts[:, 1]))
    conjugation = phases[..., :, None] * phases[..., None, :].conj()
    for axis in range(2):
        blocks[axis + 1] += 1j * (shifts[:, axis, None] - shifts[None, :, axis]) * blocks[0]
    blocks = [block * conjugation for block in blocks]
    if name == 'moving_mixture':
        angle = .53 * np.cos(horizontal + vertical) + .27 * np.cos(horizontal - 2 * vertical)
        rates = [-.53 * np.sin(horizontal + vertical) - .27 * np.sin(horizontal - 2 * vertical),
                 -.53 * np.sin(horizontal + vertical) + .54 * np.sin(horizontal - 2 * vertical)]
        rotation = np.broadcast_to(np.eye(size), blocks[0].shape).copy()
        generator = np.zeros((size, size))
        generator[0, 3], generator[3, 0] = -1, 1
        rotation[..., 0, 0] = rotation[..., 3, 3] = np.cos(angle)
        rotation[..., 0, 3], rotation[..., 3, 0] = -np.sin(angle), np.sin(angle)
        blocks = [rotation @ block @ np.swapaxes(rotation, -1, -2) for block in blocks]
        for axis in range(2):
            blocks[axis + 1] += rates[axis][..., None, None] * (generator @ blocks[0] - blocks[0] @ generator)
    return blocks, shifts


def berry_number(projector):
    size = projector.shape[-1] // 2
    occupied = np.linalg.eigh(projector)[1][..., -size:]
    adjoint = np.swapaxes(occupied.conj(), -1, -2)
    determinants = [np.linalg.det(adjoint @ np.roll(occupied, -1, axis=axis)) for axis in range(2)]
    assert min(abs(determinant).min() for determinant in determinants) > 1e-4
    horizontal, vertical = [determinant / abs(determinant) for determinant in determinants]
    product = horizontal * np.roll(vertical, -1, axis=0) * np.roll(horizontal.conj(), -1, axis=1) * vertical.conj()
    return float(np.angle(product).sum() / (2 * math.pi))


def apply(operator, vector):
    return (operator @ vector[..., None])[..., 0]


def two_form(first, second):
    return 2 * float(np.mean(np.sum(first.conj() * second, axis=-1).imag))


def inspect_pair(matrices, slopes, horizontal, vertical, first, second, displacement):
    projector, derivative_x, derivative_y = matrices
    distance_x, distance_y = displacement
    argument = horizontal * distance_x + vertical * distance_y
    bond = np.mean(np.exp(1j * argument) * projector[..., first, second])
    amplitude = 2 * abs(bond)
    sign = bond.conjugate() / abs(bond) if abs(bond) > 1e-13 else 1
    good = np.zeros((*horizontal.shape, projector.shape[-1]), dtype=complex)
    good[..., first] = np.exp(-.5j * argument) / math.sqrt(2)
    good[..., second] = sign * np.exp(.5j * argument) / math.sqrt(2)
    bad = good.copy()
    bad[..., second] *= -1
    occupied_good = apply(projector, good)
    occupied_bad = apply(projector, bad)
    hole = good - occupied_good
    defect = (1 - amplitude) / 2
    assert abs(np.sum(abs(hole)**2, axis=-1).mean() - defect) < 1e-12
    assert abs(np.sum(abs(occupied_bad)**2, axis=-1).mean() - defect) < 1e-12
    part_good = two_form(apply(derivative_x, occupied_good), apply(derivative_y, occupied_good))
    part_bad = two_form(apply(derivative_x, occupied_bad), apply(derivative_y, occupied_bad))
    covariant_x = apply(derivative_x, hole) - .5j * distance_x * occupied_bad
    covariant_y = apply(derivative_y, hole) - .5j * distance_y * occupied_bad
    residual = abs(part_good + two_form(covariant_x, covariant_y))
    connection_square = abs(two_form(-.5j * distance_x * occupied_bad, -.5j * distance_y * occupied_bad))
    direct = 2 * math.prod(slopes)
    moving = defect * (4 * math.prod(slopes) + slopes[0] * abs(distance_y) + slopes[1] * abs(distance_x))
    assert all(abs(distance) * amplitude <= 2 * slope + 2e-7 for distance, slope in zip(displacement, slopes))
    assert abs(part_good + part_bad) <= min(direct, moving) + 3e-6
    return dict(orbitals=[first, second], displacement=list(map(int, displacement)), amplitude=float(amplitude),
                curvature=part_good + part_bad, stokes_residual=residual, phase_square_residual=connection_square,
                direct_bound=direct, moving_bound=moving)


def audit(name, mesh):
    nodes = 2 * math.pi * np.arange(mesh) / mesh
    horizontal, vertical = np.meshgrid(nodes, nodes, indexing='ij')
    matrices, shifts = model(horizontal, vertical, name)
    copies = 1
    if name == 'internal':
        shifted, _ = model(horizontal + math.pi, vertical, name)
        folded = []
        for original, translated in zip(matrices, shifted):
            diagonal, off = (original + translated) / 2, (original - translated) / 2
            folded.append(np.concatenate((np.concatenate((diagonal, off), axis=-1),
                                          np.concatenate((off, diagonal), axis=-1)), axis=-2))
        matrices, copies = folded, 2
        pairs = [(0, 1, (0, 0)), (4, 5, (0, 0)), (2, 6, (1, 0)), (3, 7, (1, 0))]
    else:
        pairs = [(slot, slot + 1, shifts[slot + 1] - shifts[slot]) for slot in range(0, len(shifts), 2)]
    slopes = [float(abs(np.linalg.eigvalsh(derivative)).max()) for derivative in matrices[1:]]
    checks = [inspect_pair(matrices, slopes, horizontal, vertical, *pair) for pair in pairs]
    curvature = 2 * math.pi * sum(row['curvature'] for row in checks) / copies
    independent = berry_number(matrices[0]) / copies
    expected = {'charge_three': 3, 'opposite': 0, 'atomic': 0, 'negative': -1}.get(name, 1)
    assert abs(independent - expected) < 1e-9
    assert abs(curvature - independent) < 3e-6
    assert max(row['stokes_residual'] for row in checks) < 1e-6
    assert max(row['phase_square_residual'] for row in checks) < 1e-13
    if name == 'internal':
        assert all(row['amplitude'] > .1 and abs(row['curvature']) > 1e-3 for row in checks[-2:])
    return dict(name=name, mesh=mesh, fiber_dimension=matrices[0].shape[-1], copies=copies,
                chern_from_pairs=curvature, chern_from_links=independent, pairs=checks)


def audit_lift(mesh):
    shape = np.array([3, 2])
    assert all(mesh % shape == 0)
    sites = np.array(list(np.ndindex(tuple(shape))))
    copies = len(sites)
    shifts = 2 * math.pi * sites / shape
    fourier = np.exp(1j * (shifts @ sites.T)) / math.sqrt(copies)
    nodes = 2 * math.pi * np.arange(mesh) / mesh
    horizontal, vertical = np.meshgrid(nodes, nodes, indexing='ij')
    translates = [model(horizontal + shift[0], vertical + shift[1], 'onsite')[0] for shift in shifts]
    primitive = translates[0]
    size = 2 * copies
    matrices = [np.einsum('lu,lxyab,lv->xyuavb', fourier.conj(), np.stack(entries), fourier,
                          optimize=True).reshape(mesh, mesh, size, size) for entries in zip(*translates)]
    slopes = [float(abs(np.linalg.eigvalsh(part)).max()) for part in primitive[1:]]
    slope_error = max(abs(abs(np.linalg.eigvalsh(part)).max() - slope) for part, slope in zip(matrices[1:], slopes))
    assert slope_error < 1e-12
    assignments = [(0, 4, (0, 0)), (1, 3, (0, 0)), (2, 11, (-1, 0)),
                   (5, 8, (1, -2)), (6, 10, (0, 0)), (7, 9, (0, 0))]
    assert sorted(index for first, second, _ in assignments for index in (first, second)) == list(range(size))
    checks, errors = [], []
    for first, second, winding in assignments:
        displacement = sites[second // 2] - sites[first // 2] + shape * winding
        phase = np.exp(1j * (horizontal * displacement[0] + vertical * displacement[1]))
        expected = np.mean(phase * primitive[0][..., first % 2, second % 2])
        measured = np.mean(phase * matrices[0][..., first, second])
        errors.append(abs(expected - measured))
        checks.append(inspect_pair(matrices, slopes, horizontal, vertical, first, second, displacement))
    curvature = 2 * math.pi * sum(row['curvature'] for row in checks) / copies
    invariant = berry_number(matrices[0])
    assert max(errors) < 1e-12 and max(row['stokes_residual'] for row in checks) < 3e-6
    assert abs(invariant - copies) < 1e-9 and abs(curvature - invariant / copies) < 3e-6
    return dict(shape=shape.tolist(), mesh=mesh, supercell_matching=checks, max_bond_error=float(max(errors)),
                max_gradient_change=float(slope_error), enlarged_torus_chern=invariant,
                chern_per_primitive_copy=curvature)


def audit_optimal_internal_matching(side):
    assert side >= 4 and side % 2 == 0
    volume = side**2
    hopping = 4.
    onsite = (-1j * PAULI_Y).real
    links = [(onsite - hopping * PAULI_Z.real) / 2, (onsite - PAULI_X.real) / 2]
    kernel = np.kron(np.eye(volume), onsite)
    for location in np.ndindex(side, side):
        source = np.ravel_multi_index(location, (side, side))
        start = slice(2 * source, 2 * source + 2)
        for axis, link in enumerate(links):
            target = list(location)
            target[axis] = (target[axis] + 1) % side
            neighbor = np.ravel_multi_index(tuple(target), (side, side))
            end = slice(2 * neighbor, 2 * neighbor + 2)
            kernel[start, end] += link
            kernel[end, start] -= link.T
    graph = nx.from_numpy_array(abs(kernel))
    matching = nx.max_weight_matching(graph)
    vertices = sorted(vertex for pair in matching for vertex in pair)
    assert vertices == list(range(2 * volume))
    assert all(first % 2 == second % 2 and abs(kernel[first, second]) == hopping / 2 for first, second in matching)
    energies, frame = np.linalg.eigh(1j * kernel)
    flat = -1j * ((frame * np.sign(energies)) @ frame.conj().T)
    assert np.abs(flat.imag).max() < 1e-12
    physical = (abs(energies).sum() / 4 - .5 * sum(abs(kernel[first, second]) for first, second in matching)) / volume
    flat_for_matching = .5 - sum(flat[first, second].real * np.sign(kernel[first, second]) for first, second in matching) / (2 * volume)
    nodes = np.arange(side) * 2 * math.pi / side
    horizontal, vertical = np.meshgrid(nodes, nodes, indexing='ij')
    dispersion = np.sqrt(np.sin(vertical)**2 + (1 + np.cos(horizontal) + np.cos(vertical))**2 + (hopping * np.sin(horizontal))**2)
    predicted = .5 * (dispersion.mean() - hopping / 2)
    amplitude = hopping * np.mean(np.sin(horizontal)**2 / dispersion)
    predicted_flat = .5 * (1 - amplitude)
    assert abs(abs(energies).min() - 1) < 1e-12 and physical >= flat_for_matching - 1e-12
    assert abs(predicted - physical) < 1e-12 and abs(predicted_flat - flat_for_matching) < 1e-12
    bulk_cost_floor = hopping / math.pi - hopping / 4
    new_theorem_floor = 1 / (2 * math.pi * ((1 + math.sqrt(5)) / 2)**2 * hopping)
    assert bulk_cost_floor > new_theorem_floor
    return dict(side=side, matched_internal_bonds=len(matching), all_bonds_optimal=True,
                gap=1., velocity=[hopping, 1.], cost_finite_torus=physical,
                flat_cost_for_same_signed_matching=flat_for_matching,
                elementary_bulk_cost_lower=bulk_cost_floor, universal_bulk_cost_lower=new_theorem_floor,
                physical_fourier_discrepancy=float(abs(predicted - physical)),
                flat_fourier_discrepancy=float(abs(predicted_flat - flat_for_matching)))


def audit_intracell_multiband(mesh):
    nodes = np.arange(mesh) * 2 * math.pi / mesh
    horizontal, vertical = np.meshgrid(nodes, nodes, indexing='ij')
    mass, spectator, angle = 1.5, 1.5, .03
    fields = [np.sin(horizontal), np.cos(horizontal) + np.cos(vertical) - mass, np.sin(vertical)]
    band = sum(component[..., None, None] * pauli for component, pauli in zip(fields, (PAULI_X, PAULI_Y, PAULI_Z)))
    kernel = np.zeros((*horizontal.shape, 4, 4), dtype=complex)
    kernel[..., :2, :2], kernel[..., 2:, 2:] = band, spectator * PAULI_Y
    flat = kernel.copy()
    flat[..., :2, :2] /= np.linalg.norm(fields, axis=0)[..., None, None]
    flat[..., 2:, 2:] /= spectator
    projection = (np.eye(4) - flat) / 2
    matrices = [projection] + [np.zeros_like(kernel), np.zeros_like(kernel)]
    matrices[1][..., :2, :2], matrices[2][..., :2, :2] = projector_block(horizontal, vertical, mass, 1, 'band')[1:]
    phase = np.exp(1j * (horizontal - vertical))
    rotation = np.broadcast_to(np.eye(4, dtype=complex), kernel.shape).copy()
    rotation[..., 0, 0] = rotation[..., 3, 3] = math.cos(angle)
    rotation[..., 0, 3], rotation[..., 3, 0] = -math.sin(angle) * phase, math.sin(angle) * phase.conj()
    adjoint = np.swapaxes(rotation.conj(), -1, -2)
    kernel = rotation @ kernel @ adjoint
    matrices = [rotation @ part @ adjoint for part in matrices]
    for axis, winding in enumerate((1, -1)):
        derivative = np.zeros_like(rotation)
        derivative[..., 0, 3] = 1j * winding * rotation[..., 0, 3]
        derivative[..., 3, 0] = -1j * winding * rotation[..., 3, 0]
        connection = derivative @ adjoint
        matrices[axis + 1] += connection @ matrices[0] - matrices[0] @ connection

    change_max = 4 * (mass + 2) * math.sin(angle / 2)
    assert min(mass, spectator) - change_max > 1 + change_max
    coeff = np.fft.fft2(kernel, axes=(0, 1)) / mesh**2
    onsite_weights = [float(abs(coeff[0, 0, first, first + 1])) for first in (0, 2)]
    for first in (0, 2):
        coeff[0, 0, first, first + 1] = coeff[0, 0, first + 1, first] = 0
    competitor = float(abs(coeff).max())
    assert min(onsite_weights) >= min(mass, spectator) - change_max and competitor <= 1 + change_max
    sampled_cost = float(np.mean(np.sum(np.abs(np.linalg.eigvalsh(kernel)), axis=-1)) / 4 - sum(onsite_weights) / 2)
    projection, derivative_x, derivative_y = matrices
    slopes = [float(abs(np.linalg.eigvalsh(derivative)).max()) for derivative in matrices[1:]]
    pairs = [inspect_pair(matrices, slopes, horizontal, vertical, first, first + 1, (0, 0)) for first in (0, 2)]
    defect = sum((1 - pair['amplitude']) / 2 for pair in pairs)
    chern_pairs = 2 * math.pi * sum(pair['curvature'] for pair in pairs)
    chern_links = berry_number(projection)
    commutator = derivative_x @ derivative_y - derivative_y @ derivative_x
    reference = np.zeros((4, 4), dtype=complex)
    for first in (0, 2):
        average = projection[..., first, first + 1].mean()
        reference[first, first] = reference[first + 1, first + 1] = .5
        reference[first, first + 1] = .5 * average / abs(average)
        reference[first + 1, first] = reference[first, first + 1].conj()
    def trace_average(matrix):
        return np.trace(matrix, axis1=-2, axis2=-1).mean()

    exact_form = abs(trace_average(reference @ commutator))
    diagonal_weight = trace_average(projection @ (np.eye(4) - reference) + (np.eye(4) - projection) @ reference).real
    direct_curvature = float(2 * math.pi * trace_average((projection - reference) @ commutator).imag)
    gap = 2 - mass
    constant_frame_floor = abs(chern_links) * gap / (8 * math.pi * math.prod(slopes))
    assert abs(chern_links - 1) < 1e-10 and max(abs(chern_pairs - chern_links), abs(direct_curvature - chern_links)) < 2e-6
    assert exact_form < 2e-8 and abs(diagonal_weight - 2 * defect) < 1e-12
    assert constant_frame_floor <= gap * defect + 1e-9 and gap * defect <= sampled_cost + 1e-9
    return dict(number_of_majorana_orbitals=4, mesh=mesh, mixing_angle=angle, gap=gap,
                onsite_weight_floor=min(mass, spectator) - change_max, competitor_weight_ceiling=1 + change_max,
                onsite_weights=onsite_weights, strongest_competitor=competitor, chern_links=chern_links,
                chern_pairs=chern_pairs, chern_trace=direct_curvature, constant_reference_residual=float(exact_form),
                trace_weight_error=float(abs(diagonal_weight - 2 * defect)), slopes_sampled=slopes,
                intracell_floor_using_sampled_slopes=constant_frame_floor, flat_defect_times_gap=gap * defect,
                physical_matching_cost=sampled_cost)
