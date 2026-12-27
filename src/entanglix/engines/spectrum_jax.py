"""The lowest states of one or many models in JAX, from the tensor terms of their Hamiltonians."""

from __future__ import annotations

import math
from collections import Counter
from functools import cache, partial
from typing import Literal

import numpy as np

from entanglix._jax import configured_jax
from entanglix.models import ConstructedSystem, is_real

# The largest residual of a converged state, in GHz.
TARGET = 1e-8
# How often the filter applies the Hamiltonian to its block before it gives up.
MOST_STEPS = 40_000
# How often Davidson adds a vector for each level before it gives up.
MOST_ROUNDS = 500
# The states in the models of a batch that keep a GPU busy, measured on a Grace Hopper.
FULL_GPU = 1_000_000


class JaxEigensolver:
    """Finds the lowest states of one model or several; one object serves the points of a sweep."""

    def __init__(self, device_kind: Literal["cpu", "gpu"] = "gpu") -> None:
        self.device_kind = device_kind
        # The largest batch of each kind so far, the diagonals that each small matrix has had, and
        # whether one was complex.
        self._earlier_batches = {}

    def batch_size(self, system: ConstructedSystem, levels: int, method: str) -> int:
        """How many models like this one keep the GPU busy and fit in half of JAX's memory."""
        size = math.prod(system.dimensions)
        # The complex numbers that a solve holds for each state.
        held = {
            "jax-eigh": 6 * size,
            "jax-filter": 32 * _block(levels),
            "jax-davidson": _block(levels) + 10 * levels,
        }[method]
        [device, *_] = configured_jax().devices(self.device_kind)
        memory = device.memory_stats()["bytes_limit"] // 2
        factors = (factor for term in system.hamiltonian_terms for factor in term.factors)
        # Each model also holds its own small matrices.
        numbers = size * held + sum(np.size(factor) for factor in factors if factor is not None)
        return max(1, min(FULL_GPU // size, memory // (16 * numbers)))

    def lowest_states(
        self, systems: list[ConstructedSystem], levels: int, states: bool, method: str
    ) -> list[tuple | Exception]:
        """Each model's lowest energies, its states in columns or None, and the method.

        ``method`` is ``jax-eigh``, a full diagonalization, or one that finds a few levels without
        forming a matrix: ``jax-davidson``, fast for weak couplings, or ``jax-filter``, for any.
        The models have the same dimensions. JAX compiles for each size and storage of a batch, so
        a batch smaller than an earlier one of the same kind is filled up with its last model. A
        model that does not converge is returned as an error.
        """
        jax = configured_jax()
        dimensions = tuple(systems[0].dimensions)
        earlier = self._earlier_batches.setdefault(
            (dimensions, levels, states, method), {"size": 0, "offsets": {}, "complex": False}
        )
        layout, arrays = _packed(systems, earlier)
        size = max(len(systems), earlier["size"])
        if missing := size - len(systems):
            arrays = jax.tree.map(
                lambda array: np.concatenate([array, np.repeat(array[-1:], missing, axis=0)]),
                arrays,
            )
        with jax.default_device(jax.devices(self.device_kind)[0]):
            found = _compiled_solve()(dimensions, layout, levels, states, method, *arrays)
        energies, vectors, residuals = jax.tree.map(np.asarray, found)
        advice = "; try engine jax-filter" if method == "jax-davidson" else ""
        # Recorded only now, so that a size that ran out of memory is not filled up to.
        earlier["size"] = size
        return [
            (energies[index], vectors[index].T.astype(complex) if states else None, method)
            if residuals[index] <= TARGET
            else RuntimeError(
                f"the {levels} lowest states did not converge: the largest residual is "
                f"{residuals[index]:.1e} GHz, above {TARGET:.0e}{advice}"
            )
            for index in range(len(systems))
        ]


def _entries(matrix):
    """A matrix's nonzero rows, columns and values, and the 1 or 1j that the values lack.

    An imaginary matrix is made real, because two of them make a real coupling, which is faster
    to apply.
    """
    matrix = np.asarray(matrix)
    rows, columns = np.nonzero(matrix)
    values = matrix[rows, columns]
    if len(rows) and abs(values.imag).max() > abs(values.real).max():
        return rows, columns, -1j * values, 1j
    return rows, columns, values, 1


def _packed(systems, earlier):
    """Hamiltonians as arrays with one entry for each: diagonals, small matrices, upper bounds.

    Couplings between the same modes are matched in their order, and one that a model lacks is
    zero, as are the diagonals that a matrix lacks. The layout names every matrix's axis and its
    diagonals, or None where it is stored whole.
    """
    dimensions = systems[0].dimensions
    diagonals = np.zeros((len(systems), *dimensions))
    # Points share the matrices that a sweep does not change, so each is read once.
    read, found = {}, {key: [[] for _ in key[0]] for key in earlier["offsets"]}
    for index, system in enumerate(systems):
        position = Counter()
        for term in system.hamiltonian_terms:
            axes = tuple(axis for axis, factor in enumerate(term.factors) if factor is not None)
            scale, factors = term.coefficient_ghz, []
            for axis in axes:
                factor = term.factors[axis]
                if id(factor) not in read:
                    read[id(factor)] = _entries(factor)
                *entries, unit = read[id(factor)]
                scale = scale * unit
                factors.append(entries)
            if scale == 0 or not all(len(values) for *_, values in factors):
                continue
            if not axes:
                diagonals[index] += scale.real
                continue
            rows, columns, values = factors[0]
            values = scale * values
            if len(axes) == 1:
                own = np.zeros(dimensions[axes[0]])
                apart = rows != columns
                own[rows[~apart]] = values[~apart].real
                shape = [-1 if axis == axes[0] else 1 for axis in range(len(dimensions))]
                diagonals[index] += own.reshape(shape)
                rows, columns, values = rows[apart], columns[apart], values[apart]
                if not len(rows):
                    continue
            factors[0] = rows, columns, values
            key = axes, position[axes]
            position[axes] += len(axes) > 1
            for matrices, entries in zip(found.setdefault(key, [[] for _ in axes]), factors):
                matrices.append((index, *entries))

    earlier["complex"] |= not all(
        is_real(values)
        for matrices in found.values()
        for entries in matrices
        for *_, values in entries
    )
    kind = complex if earlier["complex"] else float
    bounds, layout, arrays = diagonals.reshape(len(systems), -1).max(axis=1), [], []
    for key in sorted(found):
        known = earlier["offsets"].setdefault(key, [set() for _ in key[0]])
        row, stored, product = [], [], 1
        for axis, entries, offsets in zip(key[0], found[key], known, strict=True):
            size = dimensions[axis]
            for _, rows, columns, _ in entries:
                offsets.update(np.unique(columns - rows).tolist())
            order = sorted(offsets)
            whole = len(order) > max(3, size // 8)
            array = np.zeros((len(systems), size if whole else len(order), size), kind)
            for index, rows, columns, values in entries:
                values = values if kind is complex else values.real
                if whole:
                    array[index, rows, columns] += values
                else:
                    array[index, np.searchsorted(order, columns - rows), rows] += values
            row.append((axis, None if whole else tuple(order)))
            stored.append(array)
            # The largest row sum of a matrix is no smaller than its largest eigenvalue.
            product = product * abs(array).sum(axis=2 if whole else 1).max(axis=1)
        bounds = bounds + product
        layout.append(tuple(row))
        arrays.append(stored)
    return tuple(layout), (diagonals.reshape(len(systems), -1), arrays, bounds)


@cache
def _compiled_solve():
    import jax

    def solve(dimensions, layout, levels, states, method, diagonals, matrices, bounds):
        apply = partial(_applied, dimensions, layout)
        kind = np.result_type(float, *(matrix.dtype for row in matrices for matrix in row))

        def one(diagonal, arrays, bound):
            find = _diagonalized if method == "jax-eigh" else _filtered
            return find(partial(apply, diagonal, arrays), len(diagonal), kind, levels, bound)

        find = (
            partial(_davidson, apply, kind, levels) if method == "jax-davidson" else jax.vmap(one)
        )
        energies, vectors, residuals = find(diagonals, matrices, bounds)
        return energies, vectors if states else None, residuals

    return jax.jit(solve, static_argnums=range(5))


def _applied(dimensions, layout, diagonal, matrices, vectors):
    """The Hamiltonian on each row of ``vectors``.

    Each small matrix acts on a view with three axes, because one axis for every mode can take
    JAX minutes to compile.
    """
    import jax.numpy as jnp

    total = diagonal * vectors
    for row, arrays in zip(layout, matrices, strict=True):
        product = vectors
        for (axis, offsets), matrix in zip(row, arrays, strict=True):
            view = product.reshape(-1, dimensions[axis], math.prod(dimensions[axis + 1 :]))
            if offsets is None:
                product = jnp.einsum("ij,ajb->aib", matrix, view)
            else:
                product = sum(
                    jnp.roll(view, -offset, axis=1) * matrix[line][:, None]
                    for line, offset in enumerate(offsets)
                )
        total = total + product.reshape(vectors.shape)
    return total


def _diagonalized(apply, size, kind, levels, bound):
    """The lowest states in rows by a full diagonalization, with a residual of 0 or nan."""
    import jax.numpy as jnp

    energies, vectors = jnp.linalg.eigh(apply(jnp.eye(size, dtype=kind)).T)
    return energies[:levels], vectors[:, :levels].T, 0 * energies.sum()


def _block(levels):
    """How many states a solve follows: more than ``levels``, so that equal levels fit."""
    return levels + max(8, levels // 2)


def _orthonormal(rows, least=0.0):
    """Orthonormal combinations of the rows, and a zero row for each direction they lack."""
    import jax.numpy as jnp

    weights, mix = jnp.linalg.eigh(rows.conj() @ rows.mT)
    kept = weights > jnp.maximum(1e-14 * weights[..., -1:], least)
    scale = jnp.where(kept, 1 / jnp.sqrt(jnp.where(kept, weights, 1)), 0)
    return (mix * scale[..., None, :]).mT @ rows


def _davidson(apply, kind, levels, diagonals, matrices, bounds):
    """Each model's lowest states in rows by block Davidson, with their largest residual.

    The basis starts from the lowest bare states. Each round adds a direction for every level:
    its residual, divided by the distance of the bare energies from its energy. The models share
    the rounds, so that the basis is changed in place.
    """
    import jax
    import jax.numpy as jnp

    points, size = diagonals.shape
    block = _block(levels)
    room = block + 3 * levels
    # An unused row of the basis counts as a state above every other.
    highest = abs(bounds)[:, None]
    unused = 2 * highest + 1

    @jax.vmap
    def images(diagonal, arrays, rows):
        # One vector at a time, to save memory.
        return jax.lax.map(lambda row: apply(diagonal, arrays, row[None])[0], rows)

    def fresh(rows, basis, used):
        """The rows' directions outside the basis, and a zero row for each that is lost."""
        rows = rows / jnp.maximum(jnp.linalg.norm(rows, axis=2, keepdims=True), 1e-300)
        for _ in range(2):
            inside = (rows @ basis.conj().mT) * used[:, None]
            rows = _orthonormal(rows - inside @ basis, least=1e-20)
        return rows

    def widened(basis, small, used, rows, place):
        """The basis with more rows, its states, their next directions and largest residual."""
        products = images(diagonals, matrices, rows)
        basis = jax.lax.dynamic_update_slice(basis, rows, (0, place, 0))
        used = jax.lax.dynamic_update_slice(used, jnp.linalg.norm(rows, axis=2) > 0.5, (0, place))
        products = (basis.conj() @ products.mT) * used[:, :, None]
        small = jax.lax.dynamic_update_slice(small, products, (0, 0, place))
        small = jax.lax.dynamic_update_slice(small, products.conj().mT, (0, place, 0))
        above = jax.vmap(jnp.diag)(jnp.where(used, 0, unused))
        energies, mix = jnp.linalg.eigh(small + above)
        energies, mix = energies[:, :block], mix[:, :, :block]

        states, found = mix[:, :, :levels].mT @ basis, energies[:, :levels, None]
        errors = images(diagonals, matrices, states) - found * states
        residuals = jnp.linalg.norm(errors, axis=2).max(axis=1)
        residuals = jnp.where(found[:, -1, 0] < unused[:, 0] - highest[:, 0], residuals, jnp.inf)
        # Bare energies close to a level say little about its error, so the distance has a floor.
        spread = energies[:, -1:, None] - energies[:, :1, None]
        distance = jnp.maximum(abs(diagonals[:, None] - found), 0.1 * spread + 1e-6)
        return basis, small, used, energies, mix, errors / distance, residuals

    state = (
        jnp.zeros((points, room, size), kind),
        jnp.zeros((points, room, room), kind),
        jnp.zeros((points, room), bool),
    )
    negated, lowest = jax.lax.top_k(-diagonals, block)
    # The random part finds levels that no coupling joins to these bare states. It is largest
    # near the levels asked for, or a large model would leave too little of it there, and has a
    # floor for a level that a strong coupling brings down from far above.
    above = jnp.maximum(diagonals + negated[:, levels - 1 : levels], 0)
    weights = 1 / (above + 0.1 * (negated[:, :1] - negated[:, -1:]) + 1e-6)
    weights = 0.1 * weights / jnp.linalg.norm(weights, axis=1, keepdims=True)
    weights = jnp.maximum(weights, 1e-3 / size**0.5)
    for place in range(0, block, levels):
        chosen = lowest[:, place : place + levels]
        count = chosen.shape[1]
        rows = weights[:, None] * jax.random.normal(jax.random.key(place), (count, size))
        rows = rows.astype(kind)
        rows = rows.at[jnp.arange(points)[:, None], jnp.arange(count), chosen].add(1)
        state = widened(*state[:3], fresh(rows, state[0], state[2]), place)

    def unfinished(state):
        *_, residuals, _, rounds = state
        return ~(residuals <= TARGET).all() & (rounds < MOST_ROUNDS)

    def improved(state):
        basis, small, used, energies, mix, directions, _, place, rounds = state

        def restarted():
            """The basis with only its lowest states."""
            order = jnp.arange(block)
            return (
                basis.at[:, :block].set(mix.mT @ basis),
                jnp.zeros_like(small).at[:, order, order].set(energies),
                jnp.zeros_like(used).at[:, :block].set(energies < unused - highest),
                block,
            )

        basis, small, used, place = jax.lax.cond(
            place == room, restarted, lambda: (basis, small, used, place)
        )
        rows = fresh(directions, basis, used)
        return *widened(basis, small, used, rows, place), place + levels, rounds + 1

    basis, _, _, energies, mix, _, residuals, *_ = jax.lax.while_loop(
        unfinished, improved, (*state, block, 0)
    )
    return energies[:, :levels], mix[:, :, :levels].mT @ basis, residuals


def _filtered(apply, size, kind, levels, bound):
    """The lowest states in rows by a Chebyshev filter, with their largest residual.

    A polynomial of the Hamiltonian amplifies the block's low states against everything above its
    edge, and a diagonalization within the block follows, until the residuals are small enough.
    """
    import jax
    import jax.numpy as jnp

    block = _block(levels)

    def diagonalized(rows):
        """The block's best states and energies, their largest residual, and H on the states."""
        rows = _orthonormal(_orthonormal(rows))
        images = apply(rows)
        inner = rows.conj() @ images.T
        # A zero row has no residual, so it goes above every state, and may not be kept.
        lost = jnp.linalg.norm(rows, axis=1) < 0.5
        inner = (inner + inner.conj().T) / 2
        energies, mix = jnp.linalg.eigh(inner + jnp.diag(jnp.where(lost, 2 * abs(bound) + 1, 0.0)))
        states, images, energies = (
            (mix.T @ rows)[:block],
            (mix.T @ images)[:block],
            energies[:block],
        )
        residuals = jnp.linalg.norm(images - energies[:, None] * states, axis=1)
        complete = jnp.linalg.norm(states, axis=1).min() > 0.5
        return states, images, energies, jnp.where(complete, residuals[:levels].max(), jnp.inf)

    # Block Lanczos from as many random vectors as the block holds: fewer could not hold every
    # copy of a group of equal levels.
    start = jax.random.normal(jax.random.key(1), (block, size), float).astype(kind)
    basis = last = _orthonormal(_orthonormal(start))
    for _ in range(2):
        last = apply(last)
        for _ in range(2):
            last = _orthonormal(last - (last @ basis.conj().T) @ basis)
        basis = jnp.concatenate([basis, last])

    def unfinished(state):
        *_, residual, steps = state
        return ~(residual <= TARGET) & (steps < MOST_STEPS)

    def improved(state):
        states, images, energies, _, steps = state
        lowest = energies[0]
        # The margins keep the edge off a group of equal levels that the block cuts through.
        margin = jnp.maximum(1.02 * (energies[-1] - lowest), 3.29e-4 * (bound - lowest))
        edge = lowest + margin
        # At least as wide as the block, or the polynomial makes its states parallel.
        top = jnp.maximum(bound, edge + margin)
        top = jnp.where(top > lowest, top, lowest + 1)
        middle, half = (top + edge) / 2, jnp.maximum((top - edge) / 2, 1e-300)
        # Enough steps to amplify the lowest state a million times, within limits. The first edge
        # comes from random vectors, and is too rough for a long polynomial.
        rate = jnp.arccosh(jnp.maximum((middle - lowest) / half, 1 + 1e-12))
        most = jnp.where(steps == 0, 20, 400)
        degree = jnp.clip(jnp.log(2e6) / rate, 8, most).astype(int)
        # In a batch, the longest polynomial sets the time, so a finished model takes one step.
        degree = jnp.where(unfinished(state), jnp.minimum(degree, MOST_STEPS - steps), 1)

        # The Chebyshev recursion, scaled so that the lowest state keeps its size.
        first = half / (lowest - middle)

        def step(_, terms):
            before, now, scale = terms
            following = 1 / (2 / first - scale)
            shifted = apply(now) - middle * now
            return (
                now,
                2 * following / half * shifted - scale * following * before,
                following,
            )

        once = (images - middle * states) * (first / half)
        _, filtered, _ = jax.lax.fori_loop(1, degree, step, (states, once, first))
        return *diagonalized(filtered), steps + degree

    states, _, energies, residual, _ = jax.lax.while_loop(
        unfinished, improved, (*diagonalized(basis), 0)
    )
    return energies[:levels], states[:levels], residual
