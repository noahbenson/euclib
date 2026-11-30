# -*- coding: utf-8 -*-
###############################################################################
# euclib/utils/_pycore.py
#
# AI-ASSISTANCE NOTICE
# This file was written with AI assistance and has not yet been carefully
# reviewed by a human. Verify behaviour against the tests.
'''Pure-Python implementations of ``euclib``'s performance-critical kernels.

Every function in this module has a counterpart in the optional ``euclib._c``
extension. The versions here are the definition of correct behavior: the C
implementations are tested for parity against them. When the C extension cannot
be built or loaded, these are what run.

Functions here dispatch between NumPy and PyTorch themselves; they do not rely
on ``immlib``'s ``numapi`` machinery, so that they remain usable as a fallback
in any environment.
'''

# Dependencies ###############################################################

from __future__ import annotations

import numpy as np
import immlib.math as im
from numpy import (
    arange, asarray, clip, concatenate, full, inf, isfinite, linalg, maximum,
    nan, ones, sort, sqrt, stack, unique, where, zeros)

from itertools import combinations
from math import atan2

from immlib import is_numeric, math as imath, quant

from .._init import checktorch


# Predicates #################################################################

def is_pointdata(x, /, dims=(1, 2, 3), *, shape=None, ndim=(1, 2), dtype=None):
    '''Determines whether ``x`` is a valid array of point or coordinate data.

    A valid coordinate payload is a numeric array-like --- a NumPy array, a
    PyTorch tensor, a SciPy sparse array, or a ``pint`` quantity with one of
    those as its magnitude --- that has a dimensionality in ``ndim`` and whose
    leading ("channel") dimension is one of ``dims``. ``immlib.is_numeric``
    performs the type, dtype, and dimensionality checks.

    Parameters
    ----------
    x : object
        The object to test.
    dims : sequence of int, optional
        The permitted sizes of the leading channel dimension. The default is
        ``(1, 2, 3)``.
    shape : tuple or None, optional
        When provided, the trailing spatial dimensions of ``x`` must match this
        shape exactly. The default, ``None``, permits any trailing shape.
    ndim : int or sequence of int, optional
        The permitted total numbers of dimensions. The default is ``(1, 2)``.
    dtype : dtype-like or None, optional
        When provided, ``x``'s dtype must match this value (or one of its
        values, if a tuple is given). The default, ``None``, permits any
        numeric dtype.

    Returns
    -------
    bool
        ``True`` if ``x`` is valid coordinate data and ``False`` otherwise.
    '''
    if not is_numeric(x, dtype=dtype, ndim=ndim, sparse=False):
        return False
    xshape = tuple(x.shape)
    if len(xshape) < 1 or xshape[0] not in dims:
        return False
    if shape is not None and xshape[1:] != tuple(shape):
        return False
    return True


# Backend Conversion ########################################################

def _as_numpy(x, /):
    '''Returns a NumPy view of an array or tensor, detaching gradients.

    The kernels that use this search for the simplex that contains a position,
    which is a selection: the answer is a simplex index, and the weights within
    the chosen simplex are the only part that varies continuously. Such a
    selection is not differentiable, so detaching a tensor's gradient is
    correct here rather than merely convenient --- and, unlike ``numpy.asarray``
    on a tensor that requires a gradient, it does not fail.
    '''
    if type(x).__module__.split('.')[0] == 'torch':
        return asarray(x.detach().cpu())
    return asarray(x)


# Measures ###################################################################

def simplex_measures(coords, indices):
    '''Computes the measure of each simplex: its length, area, or volume.

    The measure of a simplex is its 0-dimensional extent: the length of a
    segment, the area of a triangle, and the volume of a tetrahedron. Vertices
    have no extent, so their measure is zero.

    Parameters
    ----------
    coords : numpy.ndarray or torch.Tensor
        A ``(D, N)`` matrix of coordinates.
    indices : array-like
        A ``(K+1, M)`` integer matrix of simplex corners.

    Returns
    -------
    measures : array-like
        A length-``M`` vector of measures, in the backend of ``coords``.
    '''
    indices = asarray(indices)
    order = indices.shape[0] - 1
    if order == 0:
        # A vertex is a point; it has no length, area, or volume.
        return zeros(indices.shape[1])
    # The vectors from the simplex's first corner to each of its others.
    origin = coords[:, indices[0]]
    edges = [coords[:, indices[i]] - origin
             for i in range(1, order + 1)]
    if order == 1:
        return imath.sqrt(imath.sum(edges[0] * edges[0], axis=0))
    if order == 2:
        gram = imath.sum(edges[0] * edges[0], axis=0) * imath.sum(
            edges[1] * edges[1], axis=0) - imath.sum(
                edges[0] * edges[1], axis=0) ** 2
        # The Gram determinant is the squared area of the parallelogram; it can
        # dip fractionally below zero for a degenerate triangle.
        return 0.5 * imath.sqrt(_clip_positive(gram, coords))
    if order == 3:
        det = _determinant3(edges[0], edges[1], edges[2])
        return _abs(det) / 6.0
    raise ValueError(f"no measure is defined for simplices of order {order}")


def _clip_positive(x, like, /):
    '''Clamps small negative values to zero, keeping the backend of ``like``.

    Through immlib's ``maximum`` rather than either backend's own clamp,
    because what arrives here is a quantity: ``x`` is the gram determinant,
    which ``simplex_measures`` computes with immlib's arithmetic like everything
    else it does, and a quantity has no dispatch for ``torch.clamp``. That made
    the function *refuse* a tensor rather than merely mishandle one --- it
    raised ``Multiple dispatch failed`` --- so the measures promised the
    coordinates' backend and did not deliver it.

    The zero is written ``0.0 * x`` rather than ``0.0``. The coordinates may
    carry units, so the determinant does too; a bare zero does not align with
    one, and a geometry in meters would be refused where a bare array was
    accepted --- which is how the first version of this fix broke the test that
    the measures carry the coordinates' units. Zero times ``x`` is zero in
    ``x``'s own units, so the alignment is satisfied and the units survive.

    ``like`` is no longer read, and is kept in the signature: it names the array
    whose backend the answer is in, which is what says this is backend-neutral.
    '''
    return imath.maximum(x, imath.multiply(0.0, x))


def _abs(x, /):
    '''Returns the elementwise absolute value, for any supported backend.'''
    return x.__abs__()


def _determinant3(u, v, w, /):
    '''Returns the determinant of three 3-dimensional column vectors.'''
    return (u[0] * (v[1] * w[2] - v[2] * w[1])
            - u[1] * (v[0] * w[2] - v[2] * w[0])
            + u[2] * (v[0] * w[1] - v[1] * w[0]))


# Point Location #############################################################

def nearest_vertices(coords, query, tree=None):
    '''Finds the nearest coordinate to each query position.

    Parameters
    ----------
    coords : numpy.ndarray
        A ``(D, N)`` matrix of coordinates.
    query : numpy.ndarray
        A ``(D, Q)`` matrix of query positions.
    tree : SpatialTree or None, optional
        A spatial index over the coordinates. When one is given, the nearest
        coordinate is found through it; the answer is the same either way. The
        default, ``None``, compares every coordinate.

    Returns
    -------
    index : numpy.ndarray
        A length-``Q`` vector of the column of ``coords`` nearest each query.
    '''
    if tree is not None:
        (index, _) = tree.nearest(_as_numpy(query), k=1)
        return index[0]
    coords = _as_numpy(coords)
    query = _as_numpy(query)
    if coords.ndim != 2 or query.ndim != 2:
        raise ValueError("coords and query must be 2-dimensional matrices")
    if coords.shape[0] != query.shape[0]:
        raise ValueError(
            f"coords and query must share a dimension; found {coords.shape[0]}"
            f" and {query.shape[0]}")
    # (N, Q) squared distances, one column per query position.
    diff = coords[:, :, None] - query[:, None, :]
    d2 = (diff * diff).sum(axis=0)
    return d2.argmin(axis=0)


def project_onto_face(face, query):
    '''Projects query positions onto the affine hull of a set of corners.

    Parameters
    ----------
    face : numpy.ndarray
        A ``(D, S, M)`` array of the corners of ``M`` faces, each with ``S``
        corners.
    query : numpy.ndarray
        A ``(D, Q)`` matrix of query positions.

    Returns
    -------
    weight : numpy.ndarray
        A ``(S, M, Q)`` array of barycentric weights within each face. The
        weights of each face and query sum to one, but need not be
        non-negative: a negative weight means the projection lies outside the
        face.
    inside : numpy.ndarray
        A ``(M, Q)`` boolean array that is ``True`` where the projection lies
        within the face, and so where the weights are all non-negative.
    d2 : numpy.ndarray
        A ``(M, Q)`` array of squared distances from each query to its
        projection.
    '''
    face = _as_numpy(face)
    query = _as_numpy(query)
    (d, s, m) = face.shape
    q = query.shape[1]
    if d != query.shape[0]:
        raise ValueError(
            f"the query positions have dimension {query.shape[0]}, but the"
            f" geometry's coordinates have dimension {d}")
    origin = face[:, 0].T[:, :, None]                  # (M, D, 1)
    if s == 1:
        weight = ones((1, m, q))
    else:
        # The edge vectors from each face's first corner to its others.
        edges = face[:, 1:].transpose(2, 0, 1) - origin  # (M, D, S-1)
        rel = query.T[None, :, :].transpose(0, 2, 1) - origin   # (M, D, Q)
        et = edges.transpose(0, 2, 1)                  # (M, S-1, D)
        # Solve the normal equations of the regression of the query onto the
        # face's edges, by pseudo-inverse so that a degenerate face yields a
        # regression rather than an error.
        rest = linalg.pinv(et @ edges) @ (et @ rel)    # (M, S-1, Q)
        # The regression solves for the weights of the face's corners 1 through
        # S-1; corner 0's weight is what remains of the unit sum. The weights
        # come back in corner order, so that a caller can drop the last one and
        # imply it, as local coordinates are stored.
        last = 1.0 - rest.sum(axis=1)                  # (M, Q)
        weight = concatenate(
            [last[None, :, :], rest.transpose(1, 0, 2)], axis=0)  # (S, M, Q)
    near = (face[:, :, :, None] * weight[None, :, :, :]).sum(axis=1)
    diff = query[:, None, :] - near
    d2 = (diff * diff).sum(axis=0)
    # A projection onto a face is only meaningful if it lies within the face.
    inside = (weight >= -_TOLERANCE).all(axis=0)
    return (weight, inside, d2)


#: How far outside a face a projection may fall and still count as inside it.
#: A projection that is fractionally outside is accepted because it is, to
#: within rounding, the same point as the true closest one.
_TOLERANCE = 1e-9

#: The number of candidates of one position beyond which the indexed search
#: gives up on its widening and answers from the whole mesh instead. A search
#: whose radius has grown to this reaches nearly every simplex, which means the
#: index is no longer narrowing anything down; the global search is then both
#: correct --- the candidates are a subset of what it examines --- and, because
#: it is one array-shaped call rather than one call per candidate, far quicker.
_MAX_SLOTS = 4096


def project_onto_face_paired(face, query):
    '''Projects each query onto the affine hull of its own face.

    This is ``project_onto_face`` for the case where every query has a
    *different* face --- the shape a batched nearest-simplex search arrives in,
    where each position is considering its own candidate. The two differ in what
    is paired with what, and therefore in what can be held in memory: the
    many-face form compares every face against every query, which is a
    ``(M, Q)`` answer, while this one compares each face against one query only,
    which is a ``(Q,)`` answer and never forms the product.

    Parameters
    ----------
    face : numpy.ndarray
        A ``(D, S, Q)`` array of the corners of ``Q`` faces, each with ``S``
        corners, one face per query.
    query : numpy.ndarray
        A ``(D, Q)`` matrix of query positions.

    Returns
    -------
    weight : numpy.ndarray
        A ``(S, Q)`` array of barycentric weights within each face.
    inside : numpy.ndarray
        A length-``Q`` boolean array that is ``True`` where the projection lies
        within its face.
    d2 : numpy.ndarray
        A length-``Q`` array of squared distances from each query to its
        projection.
    '''
    face = _as_numpy(face)
    query = _as_numpy(query)
    (d, s, q) = face.shape
    if d != query.shape[0] or q != query.shape[1]:
        raise ValueError(
            f"a (D, S, Q) array of faces must be paired with a (D, Q) array of"
            f" queries; found {face.shape} and {query.shape}")
    # Each query's own face, with the query's axis leading, so that every
    # stacked operation below is a batch over positions.
    per = face.transpose(2, 0, 1)                      # (Q, D, S)
    origin = per[:, :, 0:1]                            # (Q, D, 1)
    if s == 1:
        weight = ones((1, q))
    else:
        edges = per[:, :, 1:] - origin                     # (Q, D, S-1)
        rel = query.T[:, :, None] - origin                 # (Q, D, 1)
        et = edges.transpose(0, 2, 1)                      # (Q, S-1, D)
        rest = linalg.pinv(et @ edges) @ (et @ rel)        # (Q, S-1, 1)
        last = 1.0 - rest.sum(axis=1)                      # (Q, 1)
        weight = concatenate(
            [last, rest[:, :, 0]], axis=1).T               # (S, Q)
    near = (face * weight[None, :, :]).sum(axis=1)         # (D, Q)
    diff = query - near
    d2 = (diff * diff).sum(axis=0)
    inside = (weight >= -_TOLERANCE).all(axis=0)
    return (weight, inside, d2)


def barycentric_coords(coords, indices, query):
    '''Computes the barycentric coordinates of query positions on simplices.

    The coordinates are obtained by least squares: the query position, relative
    to the simplex's first corner, is regressed onto the simplex's edges. The
    regression is exact when the simplex spans the space the query lives in ---
    the usual case for a triangle mesh in 2-D and a tetrahedral mesh in 3-D ---
    and is the projection of the query onto the simplex's affine hull
    otherwise. A position inside a simplex has barycentric coordinates that are
    all non-negative and sum to one; a position outside has at least one
    negative coordinate.

    Parameters
    ----------
    coords : numpy.ndarray
        A ``(D, N)`` matrix of coordinates.
    indices : array-like
        A ``(K+1, M)`` integer matrix of simplex corners.
    query : numpy.ndarray
        A ``(D, Q)`` matrix of query positions.

    Returns
    -------
    weights : numpy.ndarray
        A ``(K+1, M, Q)`` array of barycentric coordinates.
    '''
    coords = _as_numpy(coords)
    indices = asarray(indices)
    if indices.ndim != 2 or indices.shape[0] < 2:
        raise ValueError(
            "indices must be a (K+1, M) matrix with K at least 1; found shape"
            f" {indices.shape}")
    (weight, _, _) = project_onto_face(coords[:, indices], query)
    return weight


def simplex_points(coords, indices, index, weight):
    '''Returns the position within each named simplex at the given weights.

    Parameters
    ----------
    coords : array-like
        A ``(D, N)`` matrix of coordinates.
    indices : array-like
        A ``(K+1, M)`` integer matrix of simplex corners.
    index : array-like
        A length-``Q`` vector of simplex indices.
    weight : numpy.ndarray
        A ``(K, Q)`` matrix of the first ``K`` barycentric weights; the last
        corner's weight is their complement.

    Returns
    -------
    numpy.ndarray
        A ``(D, Q)`` matrix of positions.
    '''
    coords = _as_numpy(coords)
    corners = coords[:, asarray(indices)[:, asarray(index)]]   # (D, K+1, Q)
    count = weight.shape[0]
    if count == 0:
        return corners[:, 0]
    last = 1.0 - weight.sum(axis=0)
    res = corners[:, 0] * weight[0]
    for j in range(1, count):
        res = res + corners[:, j] * weight[j]
    return res + corners[:, count] * last


def _closest_simplex_slot(coords, indices, choose, query):
    '''The closest point on one candidate simplex per query position.

    Parameters
    ----------
    coords : numpy.ndarray
        A ``(D, N)`` matrix of coordinates.
    indices : numpy.ndarray
        A ``(K+1, M)`` integer matrix of simplex corners.
    choose : numpy.ndarray
        A length-``Q`` vector of the simplex each position is considering.
    query : numpy.ndarray
        A ``(D, Q)`` matrix of positions, one per candidate.

    Returns
    -------
    d2 : numpy.ndarray
        A length-``Q`` vector of squared distances to each position's closest
        point on its candidate.
    weight : numpy.ndarray
        A ``(K, Q)`` matrix of the first ``K`` barycentric weights of that
        point.
    '''
    corners = coords[:, indices[:, choose]]        # (D, K+1, Q)
    k1 = indices.shape[0]
    total = query.shape[1]
    best_d2 = full(total, inf)
    best_w = zeros((k1, total))
    for s in range(1, k1 + 1):
        for mem in combinations(range(k1), s):
            (weight, inside, d2) = project_onto_face_paired(
                corners[:, list(mem)], query)
            # The comparison is part of the *selection*, so it is taken as
            # arrays: a distance may be a tensor when the coordinates are, and a
            # tensor will not compare against the numpy array the best-so-far
            # distance starts as. The weights themselves stay in their backend.
            better = inside & (im.to_array(d2) < best_d2)
            if not better.any():
                continue
            cand = zeros((k1, total))
            for (j, corner) in enumerate(mem):
                cand[corner] = weight[j]
            best_d2 = where(better, d2, best_d2)
            best_w = where(better[None, :], cand, best_w)
    # The last weight is the complement of the others, as local coordinates
    # store it, so it is dropped here.
    return (best_d2, best_w[:-1])


def _closest_simplex_indexed(coords, indices, query, tree):
    '''The nearest simplex to each query, by way of a spatial index.

    The index answers with the simplices whose bounding spheres come within a
    radius of a position, which is conservative in the safe direction: the
    simplex that is truly nearest is among them whenever the radius reaches it.
    So the positions are searched with a radius that grows until the answer
    found is nearer than the radius, at which point no unexamined simplex could
    be nearer and the answer is the true one.

    The positions advance **together** rather than one at a time, which is what
    makes the search pay for a mesh of any size: one call asks the index for
    every position's candidates, and one pass fits every position against its
    own candidate. The radius is shared by the positions still searching, and
    that is correct where a per-position radius would also be --- a radius
    larger than a position's own can only add simplices to its candidates, and
    the test of the answer is against the radius the search actually used ---
    and it costs nothing, because positions near one another have radii alike.
    '''
    coords = _as_numpy(coords)
    indices = asarray(indices)
    query = _as_numpy(query)
    count = indices.shape[0] - 1
    total = query.shape[1]
    out_index = zeros(total, dtype=int)
    out_weight = zeros((count, total))
    if total == 0:
        return (out_index, out_weight)
    # The nearest sphere is a lower bound on the nearest position, so the
    # largest of them is a radius no position needs to begin beyond.
    starts = maximum(asarray(tree.nearest(query, k=1)[1])[0], _TOLERANCE)
    remaining = arange(total)
    radius = float(starts.max())
    for _ in range(40):
        if remaining.size == 0:
            break
        points = query[:, remaining]
        (counts, found) = tree.candidate_runs(points, radius)
        counts = asarray(counts)
        here = remaining.size
        best_d2 = full(here, inf)
        best_w = zeros((count, here))
        best_at = zeros(here, dtype=int)
        if counts.size and counts.max() > _MAX_SLOTS:
            # The search has widened until nearly every simplex is a candidate
            # of some position, which takes a degenerate geometry. The global
            # search answers those positions --- a superset of their candidates
            # can only give the same answer --- and one call over the whole mesh
            # is faster than visiting its candidates a slot at a time.
            (idx, weight) = _closest_simplex_brute(coords, indices, points)
            out_index[remaining] = idx
            out_weight[:, remaining] = weight
            remaining = arange(0)
            break
        if counts.size and counts.max() > 0:
            begins = concatenate([[0], counts.cumsum()])[:-1]
            # One slot is the next candidate of every position that has one:
            # the fit is handed one candidate per position, so a position's
            # candidates are visited a slot at a time rather than all at once,
            # and no position-by-candidate product is ever formed.
            for slot in range(int(counts.max())):
                has = counts > slot
                if not has.any():
                    break
                (d2, weight) = _closest_simplex_slot(
                    coords, indices, found[begins[has] + slot], points[:, has])
                better = d2 < best_d2[has]
                if better.any():
                    chosen = where(has)[0][better]
                    best_d2[chosen] = d2[better]
                    best_w[:, chosen] = weight[:, better]
                    best_at[chosen] = slot
            # The answer is proven nearest when it is nearer than the radius:
            # everything unexamined is at least as far as the radius, and this
            # one is within it.
            away = sqrt(best_d2)
        else:
            away = full(here, inf)
            begins = zeros(here, dtype=int)
        settled = away <= radius
        if settled.any():
            (rows,) = where(settled)
            out_index[remaining[rows]] = found[begins[rows] + best_at[rows]]
            out_weight[:, remaining[rows]] = best_w[:, settled]
        remaining = remaining[~settled]
        if remaining.size:
            far = away[~settled]
            far = far[isfinite(far)]
            radius = max(2.0 * radius,
                         float(far.max()) if far.size else 0.0)
    if remaining.size:
        # No radius reached an answer, which takes a degenerate geometry; the
        # whole search answers what is left of it.
        for i in remaining:
            point = query[:, i:i + 1]
            (idx, weight) = _closest_simplex_brute(coords, indices, point)
            out_index[i] = idx[0]
            out_weight[:, i] = weight[:, 0]
    return (out_index, out_weight)


def closest_simplex(coords, indices, query, tree=None):
    '''Finds the nearest simplex to each query position, and the position
    within it.

    The closest point on a simplex is not, in general, the projection of the
    query onto the simplex's affine hull with its negative barycentric weights
    clamped: for a query beside a triangle's edge, that yields the wrong point
    on the edge. The closest point lies in one of the simplex's *faces* --- one
    of its vertices, edges, or (for a tetrahedron) triangular sides --- and the
    search is therefore over the faces, projecting onto each face in turn and
    keeping the closest projection that actually lies within its face.

    Parameters
    ----------
    coords : numpy.ndarray
        A ``(D, N)`` matrix of coordinates.
    indices : array-like
        A ``(K+1, M)`` integer matrix of simplex corners.
    query : numpy.ndarray
        A ``(D, Q)`` matrix of query positions.
    tree : SpatialTree or None, optional
        A spatial index over the simplices. When one is given, the search
        examines only the simplices the index reports as near, which is what
        makes it pay for a mesh of any size; the answer is the same either way.
        The default, ``None``, examines every simplex.

    Returns
    -------
    index : numpy.ndarray
        A length-``Q`` vector of the simplex containing or nearest each query.
    weight : numpy.ndarray
        A ``(K, Q)`` matrix of the first ``K`` barycentric weights within the
        chosen simplex; the final weight is their complement.
    '''
    if tree is not None:
        return _closest_simplex_indexed(coords, indices, query, tree)
    return _closest_simplex_brute(coords, indices, query)


def _face_projection(corners, query, /):
    """The projection of positions onto their own simplices' sub-faces.

    The same projection `project_onto_face` makes --- the regression of each
    position onto a face's edges by pseudo-inverse, with the weights of the
    corners --- but written with immlib's operations rather than numpy's, so
    that a position given as a tensor keeps its derivative.

    **One simplex per position, and that is the shape.** The third axis is the
    *position*, not a face: the search has already chosen which simplex each
    position lies nearest, so there is no face axis for it to be compared
    against, and every array here is ``(S, Q)``. Treating it as a face axis
    beside the query axis made the answer ``(S, Q, Q)`` and quadratic in the
    positions --- which for the example pages is 23.8 GiB and a `MemoryError`.
    """
    (d, s, q) = corners.shape
    if s == 1:
        # A single corner has the whole of the weight and no regression to make;
        # it still needs the distance computed below, since a corner is the
        # nearest point of its face for many positions and the sub-faces are
        # compared by that distance.
        weight = im.mag(quant(corners).new_ones((1, q)))
    else:
        edges = im.subtract(corners[:, 1:], corners[:, :1])        # (D, S-1, Q)
        rel = im.subtract(query[:, None, :], corners[:, :1])       # (D, 1, Q)
        # Per position, the regression of the position onto the sub-face's
        # edges: the Gram matrix is `Q` of them, each (S-1)-square.
        gram = im.pinv(im.einsum('dsq,dtq->qst', edges, edges))
        rest = im.einsum('qst,dtq,dq->sq', gram, edges,
                         im.mag(im.reshape(rel, (d, q))))
        # Summed over the sub-face's own corner axis, which is now the first:
        # there is no face axis for it to be the second.
        last = im.subtract(1.0, im.sum(rest, axis=0))              # (Q,)
        weight = im.mag(im.concatenate([last[None, :], rest], axis=0))
    # The nearest point of the sub-face to the position, and its distance.
    near = im.einsum('dsq,sq->dq', im.mag(corners), weight)
    diff = im.subtract(im.mag(query), near)
    d2 = im.sum(im.multiply(diff, diff), axis=0)
    # A projection onto a face is only meaningful within it: outside, the
    # nearest point of the face is on one of its edges or corners, which the
    # caller tests as a sub-face. With the same tolerance the numpy projection
    # uses: a projection fractionally outside is the true nearest point to
    # within rounding, and rejecting it would let the next sub-face win and
    # answer differently.
    inside = im.mag(im.all(im.greater_equal(weight, -_TOLERANCE), axis=0))
    return (weight, inside, im.mag(d2))


def face_weights(corners, query, /):
    """The weights of the nearest point *on* each simplex, to its position.

    The nearest point of a triangle to a position outside it is on one of its
    edges or at one of its corners, so the weights are not the regression onto
    the whole face --- that is a projection onto the face's *plane*, which for a
    position outside the face is a point beyond it. They are the regression onto
    whichever sub-face contains the answer, which is why this walks the
    sub-faces as the search does.

    The difference from the search is arithmetic, not logic. The search
    *selects*, and a selection carries no gradient, so it detaches and works in
    numpy. These weights are a continuous function of the position, and they are
    computed with the arguments' own arithmetic so that a tensor position has a
    derivative through them.

    Parameters
    ----------
    corners : array-like
        A ``(D, K+1, Q)`` array holding each position's chosen simplex, one
        simplex per position.
    query : array-like
        A ``(D, Q)`` matrix of positions.

    Returns
    -------
    numpy.ndarray
        A ``(K, Q)`` matrix of the first ``K`` barycentric weights within the
        position's chosen simplex; the final weight is their complement.
    """
    (d, k1, q) = corners.shape
    if d != query.shape[0]:
        raise ValueError(
            f"the query positions have dimension {query.shape[0]}, but the"
            f" geometry's coordinates have dimension {d}")
    best_d2 = full((q,), inf)
    best_w = zeros((k1 - 1, q))
    for size in range(1, k1 + 1):
        for members in combinations(range(k1), size):
            (weight, inside, d2) = _face_projection(
                corners[:, list(members)], query)
            # The comparison is part of the *selection*, so it is taken as
            # arrays: a distance may be a tensor when the coordinates are, and a
            # tensor will not compare against the numpy array the best-so-far
            # distance starts as. The weights themselves stay in their backend.
            better = inside & (im.to_array(d2) < best_d2)
            if not better.any():
                continue
            # Stacked rather than assigned into an array made as numpy: a
            # weight may be a tensor, since these are the values that carry a
            # position's derivative, and a tensor cannot be assigned into a
            # numpy array.
            pieces = [zeros((q,)) for _ in range(k1 - 1)]
            for (j, corner) in enumerate(members):
                # The last weight is what the others leave of the unit sum, so
                # it is not among the ones returned.
                if corner < k1 - 1:
                    pieces[corner] = weight[j]
            candidate = im.mag(im.stack(pieces))
            best_d2 = where(better, im.to_array(d2), best_d2)
            best_w = im.where(better[None, :], candidate, best_w)
    return im.mag(best_w)                                   # (K, Q)


def _closest_simplex_brute(coords, indices, query):
    '''The nearest simplex to each query, by examining every simplex.'''
    coords = _as_numpy(coords)
    query = _as_numpy(query)
    indices = asarray(indices)
    if indices.ndim != 2 or indices.shape[0] < 2:
        raise ValueError(
            "indices must be a (K+1, M) matrix with K at least 1; found shape"
            f" {indices.shape}")
    corners = coords[:, indices]                       # (D, K+1, M)
    k1 = indices.shape[0]
    m = indices.shape[1]
    q = query.shape[1]
    best_d2 = full((m, q), inf)
    best_w = zeros((k1, m, q))
    for s in range(1, k1 + 1):
        for mem in combinations(range(k1), s):
            (weight, inside, d2) = project_onto_face(
                corners[:, list(mem)], query)
            # The comparison is part of the *selection*, so it is taken as
            # arrays: a distance may be a tensor when the coordinates are, and a
            # tensor will not compare against the numpy array the best-so-far
            # distance starts as. The weights themselves stay in their backend.
            better = inside & (im.to_array(d2) < best_d2)
            if not better.any():
                continue
            cand = zeros((k1, m, q))
            for (j, corner) in enumerate(mem):
                cand[corner] = weight[j]
            best_d2 = where(better, d2, best_d2)
            best_w = where(better[None, :, :], cand, best_w)
    best = best_d2.argmin(axis=0)
    cols = arange(q)
    return (best, best_w[:, best, cols][:-1])


# Intersections ##############################################################

#: The relative size below which a quantity counts as zero.
_EPSILON = 1e-12

#: How far outside a plane, as a fraction of the sizes involved, a point may
#: fall and still count as lying on it. Solving for a corner and then asking
#: which side of each plane it is on does not answer the same way twice when
#: the corner lies on that plane, which it usually does; this is the width of
#: the band in which the answer is taken to be "on it".
_FEASIBILITY_EPSILON = 1e-12


def cross3(a, b, /):
    '''Returns the cross product of two sets of three-dimensional vectors.

    Parameters
    ----------
    a, b : numpy.ndarray
        ``(3, M)`` matrices of vectors.

    Returns
    -------
    numpy.ndarray
        A ``(3, M)`` matrix of cross products.
    '''
    return concatenate([
        (a[1] * b[2] - a[2] * b[1])[None, :],
        (a[2] * b[0] - a[0] * b[2])[None, :],
        (a[0] * b[1] - a[1] * b[0])[None, :]], axis=0)


def closest_segment_params(a0, a1, b0, b1):
    '''Returns the parameters of the closest points of two sets of segments.

    Each segment pair is answered with the position along each segment of the
    pair of points, one on each, that are nearest one another. Two segments
    that cross have a distance of zero, and the parameters say where they
    cross; two that do not have the parameters of their closest approach.

    Parameters
    ----------
    a0, a1 : numpy.ndarray
        The endpoints of the first segments, each ``(D, Q)``.
    b0, b1 : numpy.ndarray
        The endpoints of the second segments, each ``(D, Q)``.

    Returns
    -------
    s : numpy.ndarray
        A length-``Q`` vector of positions along the first segments, from 0 at
        ``a0`` to 1 at ``a1``.
    t : numpy.ndarray
        A length-``Q`` vector of positions along the second segments.
    '''
    a0 = _as_numpy(a0)
    a1 = _as_numpy(a1)
    b0 = _as_numpy(b0)
    b1 = _as_numpy(b1)
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    aa = (u * u).sum(axis=0)
    bb = (u * v).sum(axis=0)
    cc = (v * v).sum(axis=0)
    dd = (u * w).sum(axis=0)
    ee = (v * w).sum(axis=0)
    denom = aa * cc - bb * bb
    # Parallel segments leave the system singular; any position on the first
    # segment will do, and the clamp below settles the second.
    parallel = denom <= _EPSILON * maximum(aa * cc, _EPSILON)
    safe = where(parallel, 1.0, denom)
    s = clip(where(parallel, 0.0, (bb * ee - cc * dd) / safe), 0.0, 1.0)
    # The position along the second segment that suits that point, clamped; and
    # where the clamp bit, the position along the first must be retaken.
    degenerate = cc <= _EPSILON
    t = where(degenerate, 0.0, (bb * s + ee) / where(degenerate, 1.0, cc))
    low = t <= 0.0
    high = t >= 1.0
    t = clip(t, 0.0, 1.0)
    on_a = where(aa <= _EPSILON, 1.0, aa)
    s = where(low, clip(-dd / on_a, 0.0, 1.0),
              where(high, clip((bb - dd) / on_a, 0.0, 1.0), s))
    return (s, t)


def _faces_of(count, /):
    '''The corner sets of a simplex's faces, each ``count - 1`` of them.'''
    return [tuple(i for i in range(count) if i != k) for k in range(count)]


def _segment_meets_simplex(p, q, simplex, /):
    '''Whether a segment passes through a simplex.

    For a triangle, that is whether its endpoints straddle the plane and the
    crossing point is inside. For a tetrahedron it is the same question asked of
    each of its four faces. For a segment the simplex *is* the segment.
    '''
    count = simplex.shape[1]
    if count == 2:
        (s, t) = closest_segment_params(p.reshape(-1, 1), q.reshape(-1, 1),
                                        simplex[:, 0:1], simplex[:, 1:2])
        one = p + float(s[0]) * (q - p)
        two = simplex[:, 0] + float(t[0]) * (simplex[:, 1] - simplex[:, 0])
        return float(((one - two) ** 2).sum() ** 0.5) <= 1e-12
    if count == 3:
        return _segment_meets_triangle(p, q, simplex)
    return any(_segment_meets_triangle(p, q, simplex[:, list(face)])
               for face in _faces_of(count))


def simplexes_separation(first, second, /):
    '''The smallest distance between two simplices of any order.

    Two convex sets are closest either at a vertex of one against the other, or
    along an edge of each, or they meet. The vertices cover more than it looks:
    a simplex wholly inside another has its vertices inside, and a point inside
    is zero from the simplex that holds it, so containment needs no separate
    test.

    The edge pairs alone do not cover a crossing --- the segment two triangles
    share can end on one triangle's edge and in the other's interior, where no
    two edges cross --- so each edge is also asked whether it passes through the
    other simplex.

    Parameters
    ----------
    first, second : numpy.ndarray
        ``(D, K+1)`` matrices: each simplex's corners. A segment is ``(D, 2)``,
        a triangle ``(D, 3)``, a tetrahedron ``(D, 4)``.

    Returns
    -------
    float
        The smallest distance. Zero when the simplices meet.
    '''
    a = _as_numpy(first)
    b = _as_numpy(second)
    best = float('inf')
    for i in range(a.shape[1]):
        best = min(best, point_simplex_distance(a[:, i], b))
    for i in range(b.shape[1]):
        best = min(best, point_simplex_distance(b[:, i], a))
    if best == 0.0:
        return 0.0
    def pairs(count, /):
        return [(i, j) for i in range(count) for j in range(i + 1, count)]

    for (u, v) in pairs(a.shape[1]):
        if _segment_meets_simplex(a[:, u], a[:, v], b):
            return 0.0
    for (u, v) in pairs(b.shape[1]):
        if _segment_meets_simplex(b[:, u], b[:, v], a):
            return 0.0
    for (u, v) in pairs(a.shape[1]):
        for (s, t) in pairs(b.shape[1]):
            (ta, tb) = closest_segment_params(
                a[:, u:u + 1], a[:, v:v + 1], b[:, s:s + 1], b[:, t:t + 1])
            one = a[:, u] + float(ta[0]) * (a[:, v] - a[:, u])
            two = b[:, s] + float(tb[0]) * (b[:, t] - b[:, s])
            best = min(best, float(((one - two) ** 2).sum() ** 0.5))
    return best


def point_simplex_distance(point, simplex, /):
    '''The smallest distance from a position to a simplex of any order.'''
    point = _as_numpy(point)
    simplex = _as_numpy(simplex)
    count = simplex.shape[1]
    indices = arange(count).reshape(count, 1)
    (index, weight) = closest_simplex(simplex, indices, point.reshape(-1, 1))
    first = asarray(weight).reshape(-1)
    w = concatenate([first, [1.0 - first.sum()]])
    nearest = (simplex * w[None, :]).sum(axis=1)
    return float(((point - nearest) ** 2).sum() ** 0.5)


def _segment_meets_triangle(p, q, triangle, /):
    '''Whether a segment passes through a triangle.

    The endpoints must lie on opposite sides of the triangle's plane --- or one
    of them *in* it, which is a touch and counts --- and where the segment meets
    the plane must be inside the triangle.
    '''
    (a, b, c) = (triangle[:, 0], triangle[:, 1], triangle[:, 2])
    # `cross3` works on a (3, Q) pair of edges, so each is given a column.
    normal = cross3((b - a).reshape(-1, 1), (c - a).reshape(-1, 1)).ravel()
    (dp, dq) = (float((p - a) @ normal), float((q - a) @ normal))
    if dp * dq > 0.0:
        # Both strictly on the same side.
        return False
    if dp == 0.0 and dq == 0.0:
        # The segment lies in the plane; whether it is inside is a question
        # about two dimensions, and the caller's edge distances answer it.
        return False
    at = p + (dp / (dp - dq)) * (q - p)
    w = barycentric_in_triangle(at.reshape(-1, 1), a.reshape(-1, 1),
                                b.reshape(-1, 1), c.reshape(-1, 1))
    return bool((asarray(w) >= -1e-12).all())


def point_triangle_distance(point, triangle, /):
    '''The smallest distance from a position to a triangle.

    The closest point of a triangle is not the projection onto its plane with
    the negative barycentric weights clamped --- beside an edge that gives the
    wrong point --- so this asks `closest_simplex`, which searches the faces.
    '''
    point = _as_numpy(point)
    triangle = _as_numpy(triangle)
    coords = triangle
    indices = asarray([[0], [1], [2]])
    (index, weight) = closest_simplex(coords, indices, point.reshape(-1, 1))
    # A local coordinate stores the first K barycentric weights; the last
    # corner's is what they leave of the unit sum.
    first = asarray(weight).reshape(-1)
    w = concatenate([first, [1.0 - first.sum()]])
    # `coords` is (D, 3), one column per corner, so the weights go along its
    # second axis.
    nearest = (coords * w[None, :]).sum(axis=1)
    return float(((point - nearest) ** 2).sum() ** 0.5)


def triangles_separation(first, second, /):
    '''The smallest distance between two triangles.

    Two convex sets are closest either at a vertex of one against the other, or
    along an edge of each. Two triangles that *cross* are zero apart, and the
    edge pairs find that too: the segment they share ends where an edge of one
    meets an edge of the other, so some pair of edges crosses.

    Parameters
    ----------
    first, second : numpy.ndarray
        ``(D, 3)`` matrices: each triangle's three corners.

    Returns
    -------
    float
        The smallest distance. Zero when the triangles meet.
    '''
    a = _as_numpy(first)
    b = _as_numpy(second)
    best = float('inf')
    for i in range(3):
        best = min(best, point_triangle_distance(a[:, i], b))
        best = min(best, point_triangle_distance(b[:, i], a))
    # A crossing need not be an edge-edge one: the segment two triangles share
    # can end on one triangle's edge and in the other's interior, so each edge
    # is also asked whether it passes through the other triangle.
    for (u, v) in ((0, 1), (1, 2), (2, 0)):
        if (_segment_meets_triangle(a[:, u], a[:, v], b)
                or _segment_meets_triangle(b[:, u], b[:, v], a)):
            return 0.0
    for (u, v) in ((0, 1), (1, 2), (2, 0)):
        for (s, t) in ((0, 1), (1, 2), (2, 0)):
            (ta, tb) = closest_segment_params(
                a[:, u:u + 1], a[:, v:v + 1], b[:, s:s + 1], b[:, t:t + 1])
            one = a[:, u] + float(ta[0]) * (a[:, v] - a[:, u])
            two = b[:, s] + float(tb[0]) * (b[:, t] - b[:, s])
            best = min(best, float(((one - two) ** 2).sum() ** 0.5))
    return best


def segments_intersect(a0, a1, b0, b1, tolerance=0.0):
    '''Finds where each pair of segments meets.

    Parameters
    ----------
    a0, a1 : numpy.ndarray
        The endpoints of the first segments, each ``(D, Q)``.
    b0, b1 : numpy.ndarray
        The endpoints of the second segments, each ``(D, Q)``.
    tolerance : float, optional
        How near the two segments must come to count as meeting. The default,
        ``0``, requires an exact crossing, which is rarely true of floating
        point arithmetic; callers usually pass a fraction of the geometry's
        size.

    Returns
    -------
    hit : numpy.ndarray
        A length-``Q`` boolean vector.
    point : numpy.ndarray
        A ``(D, Q)`` matrix of meeting points, meaningful where ``hit``.
    s, t : numpy.ndarray
        The positions along each segment, as ``closest_segment_params`` gives.
    '''
    (s, t) = closest_segment_params(a0, a1, b0, b1)
    near = a0 + (a1 - a0) * s
    far = b0 + (b1 - b0) * t
    gap = near - far
    apart = sqrt((gap * gap).sum(axis=0))
    return (apart <= tolerance, (near + far) / 2.0, s, t)


def barycentric_in_triangle(point, a, b, c):
    '''Returns the barycentric coordinates of positions within a triangle.

    The positions are projected onto the triangle's plane, so the coordinates
    describe where the projection lands; they are all non-negative when the
    projection is inside the triangle.

    Parameters
    ----------
    point : numpy.ndarray
        A ``(D, Q)`` matrix of positions.
    a, b, c : numpy.ndarray
        The triangle's corners, each ``(D, Q)``.

    Returns
    -------
    weights : numpy.ndarray
        A ``(3, Q)`` matrix of barycentric weights, summing to one.
    '''
    v0 = b - a
    v1 = c - a
    v2 = point - a
    d00 = (v0 * v0).sum(axis=0)
    d01 = (v0 * v1).sum(axis=0)
    d11 = (v1 * v1).sum(axis=0)
    d20 = (v2 * v0).sum(axis=0)
    d21 = (v2 * v1).sum(axis=0)
    denom = d00 * d11 - d01 * d01
    flat = denom <= _EPSILON * maximum(d00 * d11, _EPSILON)
    safe = where(flat, 1.0, denom)
    # A degenerate triangle has no plane to speak of; its first corner answers.
    weight_b = where(flat, 0.0, (d11 * d20 - d01 * d21) / safe)
    weight_c = where(flat, 0.0, (d00 * d21 - d01 * d20) / safe)
    return stack([1.0 - weight_b - weight_c, weight_b, weight_c], axis=0)


def segments_triangles_intersect(p0, p1, v0, v1, v2, tolerance=0.0):
    '''Finds where each segment crosses each triangle.

    The segment is followed to the plane the triangle lies in, and the crossing
    is kept only if it falls within the segment and within the triangle. A
    segment parallel to the triangle's plane does not cross it.

    Parameters
    ----------
    p0, p1 : numpy.ndarray
        The endpoints of the segments, each ``(3, Q)``.
    v0, v1, v2 : numpy.ndarray
        The triangles' corners, each ``(3, Q)``.
    tolerance : float, optional
        How far outside the triangle a crossing may fall and still count, for
        the same reason ``segments_intersect`` takes one. The default is ``0``.

    Returns
    -------
    hit : numpy.ndarray
        A length-``Q`` boolean vector.
    point : numpy.ndarray
        A ``(3, Q)`` matrix of crossing points, meaningful where ``hit``.
    weight : numpy.ndarray
        A ``(3, Q)`` matrix of the barycentric weights of each crossing within
        its triangle.
    '''
    p0 = _as_numpy(p0)
    p1 = _as_numpy(p1)
    direction = p1 - p0
    normal = cross3(v1 - v0, v2 - v0)
    denom = (normal * direction).sum(axis=0)
    # Parallel segments do not cross the plane at a point.
    parallel = abs(denom) <= _EPSILON * maximum(
        sqrt((normal * normal).sum(axis=0)) * sqrt((direction * direction).sum(axis=0)),
        _EPSILON)
    reach = (normal * (v0 - p0)).sum(axis=0) / where(parallel, 1.0, denom)
    point = p0 + direction * reach
    weight = barycentric_in_triangle(point, v0, v1, v2)
    within = ((weight >= -tolerance).all(axis=0)
              & (reach >= -tolerance) & (reach <= 1.0 + tolerance)
              & ~parallel)
    return (within, point, weight)


def triangles_segments_intersect(v0, v1, v2, w0, w1, w2, tolerance=0.0):
    '''Finds the segment where each pair of triangles meets.

    Two triangles that meet meet along a segment, not over an area: each lies
    in its own plane, and the two planes meet in a line. The segment's ends are
    therefore points where an edge of one triangle crosses the other, so the
    six edge crossings --- three from each triangle --- contain the ends, and
    the pair of them that are furthest apart *is* the segment.

    This is what makes the computation cheap: it is six applications of the
    segment-against-triangle test, which already knows how to find a crossing
    and whether it lands inside, and a comparison among the results.

    Two triangles in the same plane are not handled: they meet over an area
    rather than along a segment, and no edge of either crosses the other.

    Parameters
    ----------
    v0, v1, v2 : numpy.ndarray
        The corners of the first triangles, each ``(3, Q)``.
    w0, w1, w2 : numpy.ndarray
        The corners of the second triangles, each ``(3, Q)``.
    tolerance : float, optional
        How near an edge must come to the other triangle to count as crossing
        it. The default is ``0``.

    Returns
    -------
    hit : numpy.ndarray
        A length-``Q`` boolean vector.
    start : numpy.ndarray
        A ``(3, Q)`` matrix of one end of each segment, meaningful where
        ``hit``.
    stop : numpy.ndarray
        A ``(3, Q)`` matrix of the other end. It is equal to ``start`` when
        the triangles meet at a single point.
    '''
    corners = [_as_numpy(x) for x in (v0, v1, v2, w0, w1, w2)]
    (v0, v1, v2, w0, w1, w2) = corners
    crossings = []
    for (p, q) in ((v0, v1), (v1, v2), (v2, v0)):
        (found, point, _) = segments_triangles_intersect(
            p, q, w0, w1, w2, tolerance=tolerance)
        crossings.append(where(found[None, :], point, nan))
    for (p, q) in ((w0, w1), (w1, w2), (w2, w0)):
        (found, point, _) = segments_triangles_intersect(
            p, q, v0, v1, v2, tolerance=tolerance)
        crossings.append(where(found[None, :], point, nan))
    points = stack(crossings, axis=1)               # (3, 6, Q)
    count = points.shape[1]
    spread = ((points[:, :, None, :] - points[:, None, :, :]) ** 2).sum(axis=0)
    # A crossing that never happened is not a candidate, and neither is a pair
    # of them; marking those as ``-1`` leaves the furthest real pair to win.
    spread = where(isfinite(spread), spread, -1.0)
    best = spread.reshape(count * count, points.shape[2]).argmax(axis=0)
    columns = arange(points.shape[2])
    (first, second) = (best // count, best % count)
    start = points[:, first, columns]
    stop = points[:, second, columns]
    hit = isfinite(start).all(axis=0)
    return (hit, start, stop)


# Tetrahedron and box ########################################################

def _half_spaces(tet, bounds):
    '''The half-spaces that a tetrahedron and a box occupy.

    Each is returned as a normal and an offset, with the interior on the side
    where ``normal . x <= offset``. The tetrahedron contributes the four planes
    of its faces, each oriented so that the opposite corner is inside; the box
    contributes the six planes of its sides.

    Parameters
    ----------
    tet : numpy.ndarray
        A ``(3, 4)`` matrix of the tetrahedron's corners.
    bounds : numpy.ndarray
        A ``(3, 2)`` box.

    Returns
    -------
    normals : numpy.ndarray
        A ``(3, 10)`` matrix of plane normals.
    offsets : numpy.ndarray
        A length-10 vector of plane offsets.
    '''
    normals = []
    offsets = []
    for i in range(4):
        others = [tet[:, j] for j in range(4) if j != i]
        # cross3 takes matrices of vectors, so the corners are given columns;
        # the result is taken back to a plain vector, because an offset is the
        # inner product of two vectors and not the sum of their outer one.
        normal = cross3((others[1] - others[0])[:, None],
                        (others[2] - others[0])[:, None])[:, 0]
        # Orient the plane so that the corner it omits is on the inside.
        if float((normal * (tet[:, i] - others[0])).sum()) > 0:
            normal = -normal
        normals.append(normal)
        offsets.append(float((normal * others[0]).sum()))
    for axis in range(3):
        unit = zeros(3)
        unit[axis] = 1.0
        normals.append(unit)
        offsets.append(bounds[axis, 1])
        normals.append(-unit)
        offsets.append(-bounds[axis, 0])
    return (stack(normals, axis=1), asarray(offsets))



def triangle_box_polygon(corners, bounds, tolerance=0.0):
    '''The polygon a triangle and a box share, as its corners in order.

    A triangle cut by a box is a convex polygon --- the triangle's corners that
    are inside, joined by the points where its edges cross the box's faces --- so
    it is found by clipping the triangle against each of the box's six planes in
    turn. That is Sutherland and Hodgman's method, and for a box whose faces are
    the coordinate planes each step is a comparison and a linear interpolation.

    This is what a triangle mesh contributes to a voxel: a surface has no
    interior, so the piece they share is an *area*, not a volume, and the caller
    triangulates the polygon if it wants triangles back.

    Parameters
    ----------
    corners : numpy.ndarray
        A ``(D, 3)`` matrix: the triangle's three corners, in two dimensions
        or three.
    bounds : numpy.ndarray
        A ``(D, 2)`` box, as the low and high coordinate along each axis.
    tolerance : float, optional
        How far outside a face a corner may lie and still be counted. The
        default is ``0``.

    Returns
    -------
    numpy.ndarray
        A ``(D, V)`` matrix of the polygon's corners in order around it, or a
        ``(D, 0)`` matrix when they share nothing. Fewer than three corners mean
        the same thing: a point or a segment has no area.
    '''
    corners = asarray(corners, dtype='float64')
    bounds = asarray(bounds, dtype='float64')
    # The dimension comes from the corners rather than being assumed: a
    # triangle in a plane is clipped by four planes and one in space by six,
    # and the arithmetic is the same either way.
    dim = corners.shape[0]
    poly = [corners[:, i] for i in range(corners.shape[1])]
    for axis in range(dim):
        for (value, above) in ((float(bounds[axis, 0]), True),
                               (float(bounds[axis, 1]), False)):
            if not poly:
                return zeros((3, 0))
            out = []
            count = len(poly)
            for i in range(count):
                a = poly[i]
                b = poly[(i + 1) % count]
                # How far each end is on the inside of this face. Both ends
                # being equally far means they are on the same side, so the
                # interpolation below never divides by zero.
                da = (a[axis] - value) if above else (value - a[axis])
                db = (b[axis] - value) if above else (value - b[axis])
                a_in = da >= -tolerance
                b_in = db >= -tolerance
                if a_in:
                    out.append(a)
                if a_in != b_in:
                    out.append(a + (da / (da - db)) * (b - a))
            poly = out
    if len(poly) < 3:
        return zeros((dim, 0))
    return stack(poly, axis=1)



def polygon_fan(count):
    '''Triangulates a convex polygon as a fan from its first corner.

    A convex polygon is covered by the triangles from one corner to each
    consecutive pair of the others, and there are ``count - 2`` of them. The
    polygon's corners must be in order around it, which is what
    `triangle_box_polygon` gives.

    Parameters
    ----------
    count : int
        How many corners the polygon has.

    Returns
    -------
    numpy.ndarray
        A ``(3, count - 2)`` integer matrix of corner indices, or a
        ``(3, 0)`` matrix when there are fewer than three corners and no area to
        cover.
    '''
    count = int(count)
    if count < 3:
        return zeros((3, 0), dtype='intp')
    k = arange(1, count - 1, dtype='intp')
    return stack([zeros(k.shape, dtype='intp'), k, k + 1])


def tetrahedron_box_vertices(tet, bounds, tolerance=0.0):
    '''Finds the corners of the region a tetrahedron and a box share.

    The region is the part of space that lies inside both, so its corners are
    the points where three of the ten bounding planes meet and no plane
    excludes them. That makes the search a matter of trying every triple, which
    is bounded and small: at most 120 points to test, of which the real corners
    are the ones that survive every constraint.

    Parameters
    ----------
    tet : numpy.ndarray
        A ``(3, 4)`` matrix of the tetrahedron's corners.
    bounds : numpy.ndarray
        A ``(3, 2)`` box, such as one voxel of a grid.
    tolerance : float, optional
        How far outside a plane a corner may lie and still be counted, for the
        same reason every other test here takes one. The default is ``0``.

    Returns
    -------
    numpy.ndarray
        A ``(3, V)`` matrix of the region's corners, in no particular order.
        It is empty when the two do not meet.
    '''
    tet = _as_numpy(tet)
    bounds = _as_numpy(bounds)
    (normals, offsets) = _half_spaces(tet, bounds)
    found = []
    for (i, j, k) in combinations(range(normals.shape[1]), 3):
        matrix = stack([normals[:, i], normals[:, j], normals[:, k]])
        if abs(linalg.det(matrix)) <= _EPSILON:
            continue
        point = linalg.solve(matrix, offsets[[i, j, k]])
        # A corner usually lies exactly on some of the planes it is not built
        # from, and whether a solved copy of it falls just inside or just
        # outside one of them is decided by rounding. A slack proportional to
        # the sizes involved keeps those corners, which is the difference
        # between a mesh and a grid that share a face meeting there or missing
        # each other. See the C counterpart in euclib._c._core.
        slack = _FEASIBILITY_EPSILON * max(
            float(abs(offsets).max()), float(abs(point).max()), 1.0)
        if ((normals * point[:, None]).sum(axis=0)
                <= offsets + tolerance + slack).all():
            found.append(point)
    if not found:
        return zeros((3, 0))
    # Every feasible triple yields its own copy of a corner, and the copies
    # differ in the last bits of their coordinates; exact equality would keep
    # them all, leaving a set so nearly degenerate that the hull of it cannot
    # be taken. Two copies within `step` of one another are taken to be the
    # same corner, and the first of them is the one kept. Comparing them to
    # one another rather than to a rounding grid matters: a grid puts two
    # copies of one corner in different cells whenever they fall on either
    # side of a cell's edge, which is a decision rounding should not make.
    points = asarray(found)                 # (V, 3): one row per candidate
    scale = max(float(abs(points).max()), 1.0)
    step = max(float(tolerance), 1e-9 * scale)
    kept = []
    for point in points:
        if not any(float(((point - q) ** 2).sum()) <= step * step
                   for q in kept):
            kept.append(point)
    return asarray(kept).T                  # (3, V)


#: The corner search that ``tetrahedron_box_intersection`` fills its region
#: from. It is looked up here, once per intersection, rather than called by
#: name, so that the dispatcher in ``euclib.utils._core`` can replace it with
#: the C kernel when the extension provides one: the corner search is 120 small
#: linear solves and accounts for essentially all of an intersection's cost,
#: while the decomposition that follows it operates on a dozen points.
_vertices_kernel = tetrahedron_box_vertices


def _dot(u, v, /):
    '''The inner product of two three-dimensional vectors, as plain tuples.

    Written out rather than summed over: this is called about fifty times per
    region by the filling below, where it was a third of the time spent --- a
    generator expression and a ``sum`` to add up three products.
    '''
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def _frame_of_plane(normal, /):
    '''Two unit directions across a plane, at right angles to each other.'''
    component = min(range(3), key=lambda i: abs(normal[i]))
    seed = [0.0, 0.0, 0.0]
    seed[component] = 1.0
    across = (normal[1] * seed[2] - normal[2] * seed[1],
              normal[2] * seed[0] - normal[0] * seed[2],
              normal[0] * seed[1] - normal[1] * seed[0])
    size = (across[0] * across[0] + across[1] * across[1]
            + across[2] * across[2]) ** 0.5
    across = tuple(v / size for v in across)
    along = (normal[1] * across[2] - normal[2] * across[1],
             normal[2] * across[0] - normal[0] * across[2],
             normal[0] * across[1] - normal[1] * across[0])
    return (across, along)


def _face_order(corners, normal, /):
    '''The corners of one flat face, in their order around it.

    The order is taken from where the corners are, so that two pieces meeting
    along a face --- which hold the same corners on it --- cut it into the same
    triangles. Which corner the list starts at, and which way round it goes, are
    settled from the corners too, because the fan of a face is a fan from that
    corner.
    '''
    (across, along) = _frame_of_plane(normal)
    count = len(corners)
    middle = [sum(c[i] for c in corners) / count for i in range(3)]
    angles = []
    for (i, c) in enumerate(corners):
        step = (c[0] - middle[0], c[1] - middle[1], c[2] - middle[2])
        angles.append((atan2(_dot(step, along), _dot(step, across)), i))
    angles.sort()
    order = [i for (_, i) in angles]
    first = min(range(len(order)), key=lambda k: corners[order[k]])
    order = order[first:] + order[:first]
    # The two ways round a face are mirror images, so the one that goes toward
    # the smaller of the two neighbours of the first corner is the one taken.
    if corners[order[-1]] < corners[order[1]]:
        order = [order[0]] + order[:0:-1]
    return order


def _face_is_flat(corners, normal, /):
    '''Whether a set of corners spans an area, rather than a line or a point.'''
    if len(corners) < 3:
        return False
    (across, along) = _frame_of_plane(normal)
    origin = corners[0]
    span = 0.0
    for c in corners[1:]:
        step = tuple(c[k] - origin[k] for k in range(3))
        span = max(span, abs(_dot(step, across)), abs(_dot(step, along)))
    if span == 0.0:
        return False
    # A corner that is off the line the others lie on gives the face its area.
    line = None
    for c in corners[1:]:
        step = tuple(c[k] - origin[k] for k in range(3))
        if abs(_dot(step, across)) + abs(_dot(step, along)) > 1e-9 * span:
            line = step
            break
    if line is None:
        return False
    for c in corners[1:]:
        step = tuple(c[k] - origin[k] for k in range(3))
        if abs(_dot(step, across) * line[2] - _dot(step, along) * line[1]) \
                + abs(_dot(step, across) * line[0] - _dot(step, along) * line[2]) \
                + abs(_dot(step, along) * line[0] - _dot(step, across) * line[1]) \
                > 1e-9 * span * span:
            # A corner off the line: the face has an area.
            return True
    return False


def tetrahedron_box_intersection(tet, bounds, tolerance=0.0):
    '''Decomposes the region a tetrahedron and a box share into tetrahedra.

    The region is a convex solid whose faces lie in the box's six planes and the
    tetrahedron's four, so it is filled by taking each of those planes in turn,
    cutting the face it carries into triangles, and joining each triangle to a
    point inside the solid. That is the whole construction: no hull is found and
    no connectivity is guessed at, because the region's faces are known from the
    half-spaces that made it.

    **Why the faces have to be the ones that are cut.** Two neighbouring voxels
    of a grid cut the same tetrahedron and share a face, and the pieces that meet
    along it have to cut it into the same triangles, or the volume mesh has seams
    in it. How a face is cut here is a property of the face alone --- its corners
    and where they are --- so the two sides agree by construction. Reconstructing
    the filling from the region's corner *positions* instead, by a Delaunay
    triangulation of them, makes a choice that depends on the rest of the region
    as well as on the face, and the two neighbours make it independently:
    measured on a two-cube mesh voxelized four cells across, 28 of the 64
    triangles on an interior plane were held by one tetrahedron rather than two.

    A region with exactly four corners is a tetrahedron already and is returned
    as one. The fan is over the faces that do not carry the region\'s smallest
    corner; a face that does carry it comes out cut as a fan from that corner,
    which is the face\'s own smallest, so the piece on the other side of it cuts
    it the same way.

    Parameters
    ----------
    tet : numpy.ndarray
        A ``(3, 4)`` matrix of the tetrahedron's corners.
    bounds : numpy.ndarray
        A ``(3, 2)`` box, such as one voxel of a grid.
    tolerance : float, optional
        How far outside a plane a corner may lie and still be counted. The
        default is ``0``.

    Returns
    -------
    vertices : numpy.ndarray
        A ``(3, V)`` matrix of the region's corners, and the point inside when
        one was needed.
    tetrahedra : numpy.ndarray
        A ``(4, T)`` integer matrix of the tetrahedra that fill the region,
        indexing ``vertices``.
    '''
    # A tetrahedron of no volume has no region to fill, and asking for one builds
    # the faces of a solid that is not there: the corners of a flat tetrahedron
    # are coplanar, so two of its faces are collinear and the frame across one of
    # them is a division by zero. Real data has them --- a cortical surface is
    # the white and pial surfaces of a brain, which *touch* wherever the two meet,
    # and 4.88% of the example subject's left hemisphere's prisms are flat, with
    # 4.69% of their tetrahedra enclosing nothing. The volumes are exactly zero,
    # not nearly, and the smallest nonzero one is 8.5e-07, so the test needs no
    # tolerance.
    corners = asarray(tet)
    flat = abs(_tetrahedron_volume([tuple(float(v) for v in corners[:, i])
                                    for i in range(corners.shape[1])]))
    if flat <= _EPSILON:
        return (corners[:, :0], zeros((corners.shape[0] + 1, 0), dtype=int))

    corners = asarray(tet)
    box = asarray(bounds)
    dim = corners.shape[0]
    vertices = _vertices_kernel(tet, bounds, tolerance)
    count = vertices.shape[1]
    if count < 4:
        # Three corners make a triangle and two make a segment; neither has a
        # volume to fill.
        return (vertices, zeros((dim + 1, 0), dtype=int))
    points = [tuple(float(vertices[a, i]) for a in range(dim))
              for i in range(count)]
    if count == 4:
        if abs(_tetrahedron_volume(points)) <= _EPSILON:
            return (vertices, zeros((dim + 1, 0), dtype=int))
        return (vertices, arange(4, dtype=int).reshape(4, 1))
    # The region's faces, each a run of its corners in the order they go round
    # it. Two planes can carry the same face --- a tetrahedron's face against a
    # box's, say --- and it is counted once when they do.
    (normals, offsets) = _half_spaces(corners, box)
    # A corner the corner search put on a plane is on it to within rounding, not
    # exactly, so the test of which corners a plane carries allows for that. The
    # allowance is relative to the region's size, and far below the smallest
    # distance between two corners of one, so it can only join up corners that
    # are the same point.
    extent = max([abs(v) for p in points for v in p] + [1.0])
    slack = tolerance + _EPSILON * extent
    faces = []
    seen = set()
    for column in range(normals.shape[1]):
        normal = tuple(float(v) for v in normals[:, column])
        offset = float(offsets[column])
        on = [i for i in range(count)
              if abs(_dot(normal, points[i]) - offset) <= slack]
        if len(on) < 3:
            continue
        key = tuple(sorted(on))
        if key in seen:
            continue
        flat = [points[i] for i in on]
        if not _face_is_flat(flat, normal):
            continue
        seen.add(key)
        faces.append([on[k] for k in _face_order(flat, normal)])
    if not faces:
        # Every corner in one plane, or one point: no volume to fill.
        return (vertices, zeros((dim + 1, 0), dtype=int))
    # The filling is a fan: every face that does not carry the region's smallest
    # corner is cut into triangles, and each triangle with that corner makes a
    # tetrahedron. No corner is added, and the fan over the faces that do not
    # carry it covers the region.
    #
    # A face that *does* carry that corner is not cut here. It is covered by the
    # sides of the fan instead, and it comes out cut as a fan from the same
    # corner --- which is the face's own smallest, since a corner of the region is
    # below every corner of a face it belongs to. So the piece on the other side
    # of it, which cuts that face as one of its own, cuts it the same way. That
    # is the same argument as for the faces themselves, one dimension down.
    first = min(range(count), key=lambda i: points[i])
    filled = []
    for face in faces:
        if first in face:
            continue
        for k in range(1, len(face) - 1):
            filled.append((first, face[0], face[k], face[k + 1]))
    if not filled:
        return (vertices, zeros((dim + 1, 0), dtype=int))
    return (vertices, asarray(filled, dtype=int).T)


def _tetrahedron_volume(corners, /):
    '''The signed volume of a tetrahedron, in three dimensions.'''
    (a, b, c, d) = corners
    u = [b[k] - a[k] for k in range(3)]
    v = [c[k] - a[k] for k in range(3)]
    w = [d[k] - a[k] for k in range(3)]
    return (u[0] * (v[1] * w[2] - v[2] * w[1])
            - u[1] * (v[0] * w[2] - v[2] * w[0])
            + u[2] * (v[0] * w[1] - v[1] * w[0])) / 6.0


# Prisms #####################################################################

def closest_prism(coords0, coords1, indices, tetrahedra, query,
                  per_prism=3):
    '''Locates positions within a set of prisms.

    A position within a prism is the position within its triangle on each
    surface, blended by an elevation: ``(1 - e) * X0(u, v) + e * X1(u, v)``.
    Expanding that shows it carries ``u * e`` and ``v * e`` terms, so the local
    coordinates are a *nonlinear* function of the position whenever the two
    surfaces are not parallel --- the linear machinery that inverts a simplex
    cannot invert a prism.

    .. note:: The Newton loop below is the only optimization loop in the
        library. Before the 1.0 release, its performance must be measured
        against realistic prism meshes and, if it is not acceptable, replaced
        --- by a closed-form solve on the tetrahedron rather than a global
        Newton iteration, by a smaller iteration budget, or by the C kernel
        that ``euclib._c`` will provide.

    The search therefore has two stages. The prism's tetrahedral decomposition
    says which prism contains the position and, because a tetrahedron's corners
    are prism corners, gives a first estimate of the local coordinates; that
    estimate is already exact when the surfaces are parallel. Newton's method
    then refines the estimate until it reproduces the position, which converges
    in one step for a parallel-sided prism and in a handful for a skewed one.

    Parameters
    ----------
    coords0, coords1 : numpy.ndarray
        The two surfaces, each a ``(D, N)`` matrix of coordinates.
    indices : array-like
        The ``(3, M)`` integer matrix of triangle corners.
    tetrahedra : array-like
        The ``(4, 3*M)`` integer matrix of the tetrahedra that the prisms
        decompose into, as produced by ``PrismTopology.tetrahedra``: the
        tetrahedra of each prism occupy ``per_prism`` consecutive columns, and
        index the surfaces laid end to end.
    query : numpy.ndarray
        A ``(D, Q)`` matrix of query positions.
    per_prism : int, optional
        The number of tetrahedra each prism decomposes into. The default is 3.

    Returns
    -------
    index : numpy.ndarray
        A length-``Q`` vector of the prism containing or nearest each query.
    weight : numpy.ndarray
        A ``(2, Q)`` matrix of the first two barycentric weights within each
        prism's triangle; the third is their complement.
    height : numpy.ndarray
        A ``(1, Q)`` matrix of elevations, from 0 at the first surface to 1 at
        the second.
    '''
    coords0 = _as_numpy(coords0)
    coords1 = _as_numpy(coords1)
    indices = asarray(indices)
    tetrahedra = asarray(tetrahedra)
    query = _as_numpy(query)
    (d, n) = coords0.shape
    q = query.shape[1]
    merged = concatenate([coords0, coords1], axis=1)
    # (1) The tetrahedron containing or nearest each query position.
    (tet, w) = closest_simplex(merged, tetrahedra, query)
    prism = tet // int(per_prism)
    # The tetrahedra fill the prisms, and ``closest_simplex`` clamps to the
    # simplices it is given, so the position it answers with is the nearest
    # position *on* the prisms --- the query itself when the query is inside
    # one, and the nearest position on the boundary when it is not. Solving the
    # parameterization for that position rather than for the query is what
    # keeps a position outside a prism from being answered with its own
    # extrapolation: the parameterization can be inverted just as well for a
    # position beyond the prism as for one within it.
    wanted = simplex_points(merged, tetrahedra, tet, w)
    # (2) The first estimate: each tetrahedron corner is a prism corner, and the
    # prism corners have known local coordinates --- (0,0,at the first surface)
    # for the first, (1,0,...) for the second, and (0,1,...) for the third.
    (a, b, c) = (indices[0][prism], indices[1][prism], indices[2][prism])
    corners = tetrahedra[:, tet]                        # (4, Q)
    side = (corners >= n).astype(float)
    within = corners % n
    # Each local coordinate stores the weights of the triangle's first two
    # corners; the third is their complement, as it is for a triangle mesh. A
    # tetrahedron's corners are prism corners, whose weights are known: the
    # first is 1 where the second and third are 0, and so on.
    w0 = (within == a[None, :]) * 1.0
    w1 = (within == b[None, :]) * 1.0
    full = concatenate([w, (1.0 - w.sum(axis=0))[None, :]], axis=0)  # (4, Q)
    x = (np.stack([w0, w1, side], axis=-1) * full[:, :, None]).sum(axis=0)
    # (3) Newton's method on p(w0, w1, e) - query = 0, where the position within
    # the triangle is written relative to the *third* corner so that the two
    # weights are the ones the local coordinate stores.
    (a0, b0, c0) = (coords0[:, a], coords0[:, b], coords0[:, c])
    (a1, b1, c1) = (coords1[:, a], coords1[:, b], coords1[:, c])
    e0 = a0 - c0
    e1 = b0 - c0
    f0 = (a1 - c1) - e0
    f1 = (b1 - c1) - e1
    dc = c1 - c0
    for _ in range(40):
        (u, v, e) = (x[:, 0], x[:, 1], x[:, 2])
        drift = dc + u * f0 + v * f1
        res = (c0 + u * e0 + v * e1 + e * drift) - wanted
        jac = np.stack([e0 + e * f0, e1 + e * f1, drift], axis=1)
        # The right-hand side is given a trailing axis so that solve reads it as
        # one column per query rather than as a matrix of batches.
        step = linalg.solve(jac.transpose(2, 0, 1), (-res).T[:, :, None])[:, :, 0]
        x = x + step
        if not isfinite(step).all() or np.abs(step).max() < _TOLERANCE:
            break
    return (prism, x[:, :2].T, x[:, 2][None, :])


# Spatial Subdivision ########################################################

def prism_residual(corners0, corners1, prism, indices, x, wanted, /):
    '''The residual and Jacobian of one Newton step on a prism's interior.

    A position within a prism is ``(1 - e) * X0(u, v) + e * X1(u, v)``, written
    relative to the triangle's *third* corner so that ``u`` and ``v`` are the two
    weights a `PrismLoc` stores. Newton solves that for the query.

    Parameters
    ----------
    corners0, corners1 : array-like
        The ``(3, N)`` coordinates of each surface.
    prism : array-like
        One integer per query: the prism it was found in.
    indices : array-like
        The ``(3, M)`` triangle corners.
    x : array-like
        A ``(Q, 3)`` matrix of the current ``(u, v, e)`` estimate.
    wanted : array-like
        A ``(3, Q)`` matrix of the positions being located.

    Returns
    -------
    res : array-like
        The ``(3, Q)`` residual, ``p(u, v, e) - wanted``.
    jac : array-like
        The ``(3, 3, Q)`` Jacobian of the residual in ``(u, v, e)``: the
        position's axes lead, as they do in the residual, so entry ``[i, j, q]``
        is the derivative of axis ``i`` of the residual at query ``q`` in
        direction ``j`` of ``(u, v, e)``.

    Notes
    -----
    Every operation here is `immlib.math`'s, so the loop works in whatever
    backend the arguments are in: numbers for the search, and tensors when the
    query carries a derivative that the answer should carry too.
    '''
    (a, b, c) = (indices[0][prism], indices[1][prism], indices[2][prism])
    (a0, b0, c0) = (corners0[:, a], corners0[:, b], corners0[:, c])
    (a1, b1, c1) = (corners1[:, a], corners1[:, b], corners1[:, c])
    # Every operation goes through immlib rather than Python's own arithmetic:
    # the corners are numbers and the estimate may be a tensor, and a bare `+`
    # between the two gives a tensor's error or, worse, a silent answer.
    sub = im.subtract
    e0 = im.mag(sub(a0, c0))
    e1 = im.mag(sub(b0, c0))
    f0 = im.mag(sub(sub(a1, c1), e0))
    f1 = im.mag(sub(sub(b1, c1), e1))
    dc = im.mag(sub(c1, c0))
    (u, v, e) = (x[:, 0], x[:, 1], x[:, 2])
    drift = im.mag(im.add(dc, im.add(im.multiply(u, f0), im.multiply(v, f1))))
    res = im.mag(im.subtract(
        im.add(c0, im.add(im.multiply(u, e0),
                          im.add(im.multiply(v, e1), im.multiply(e, drift)))),
        wanted))
    jac = im.mag(im.stack([im.mag(im.add(e0, im.multiply(e, f0))),
                           im.mag(im.add(e1, im.multiply(e, f1))),
                           drift], axis=1))
    return (res, jac)


def refine_prism(corners0, corners1, prism, indices, x, wanted, /):
    '''Refines a prism's local coordinates onto the positions they locate.

    The same iteration `closest_prism` runs after its search, written so that the
    answer carries whatever derivative `wanted` does. The search itself stays
    detached: which prism holds a position is a choice, and a choice has no
    derivative.

    Parameters
    ----------
    corners0, corners1 : array-like
        The ``(3, N)`` coordinates of each surface.
    prism : array-like
        One integer per query: the prism the search chose.
    indices : array-like
        The ``(3, M)`` triangle corners.
    x : array-like
        A ``(Q, 3)`` matrix: the search's starting estimate of ``(u, v, e)``.
    wanted : array-like
        A ``(3, Q)`` matrix of the positions being located.

    Returns
    -------
    array-like
        A ``(Q, 3)`` matrix of the refined ``(u, v, e)``.
    '''
    for _ in range(_PRISM_STEPS):
        (res, jac) = prism_residual(corners0, corners1, prism, indices, x,
                                    wanted)
        # One 3x3 solve per query, written as an inverse rather than a
        # factorization: the systems are tiny, and a `pinv` is the one batched
        # linear solve every backend immlib reaches agrees on. Both arrays carry
        # the position's *axes* leading --- one matrix per axis and one row per
        # axis --- so both are read query-first before the contraction.
        mat = im.mag(im.permute(jac, (2, 0, 1)))             # (Q, 3, 3)
        rhs = im.mag(im.permute(res, (1, 0)))                # (Q, 3)
        step = im.mag(im.einsum('qij,qj->qi', im.pinv(mat),
                                im.multiply(-1.0, rhs)))
        x = im.mag(im.add(x, step))
    return x


#: How many Newton steps to take before giving up on a prism.
_PRISM_STEPS = 40



def bounds_of(coords, indices=None):
    '''Returns the bounding box of a set of points or of a set of simplices.

    Parameters
    ----------
    coords : array-like
        A ``(D, N)`` matrix of coordinates.
    indices : array-like or None, optional
        Simplex corners, as a ``(K+1, M)`` integer matrix. The default,
        ``None``, takes the box of every coordinate.

    Returns
    -------
    bounds : numpy.ndarray
        A ``(D, 2)`` matrix whose first column is the minimum along each axis
        and whose second column is the maximum.
    '''
    coords = _as_numpy(coords)
    pts = coords if indices is None else coords[:, asarray(indices)].reshape(
        coords.shape[0], -1)
    return concatenate([pts.min(axis=1)[:, None], pts.max(axis=1)[:, None]],
                       axis=1)


def simplex_boxes(coords, indices):
    '''Returns a center and a radius for each simplex.

    The center is the middle of the simplex's bounding box and the radius is
    the distance from that center to a corner of the box, so every point of the
    simplex lies within ``radius`` of the center. The box is a cheap thing for
    a spatial index to store, where the simplex itself would be expensive.

    Parameters
    ----------
    coords : array-like
        A ``(D, N)`` matrix of coordinates.
    indices : array-like
        A ``(K+1, M)`` integer matrix of simplex corners.

    Returns
    -------
    centers : numpy.ndarray
        A ``(D, M)`` matrix of box centers.
    radii : numpy.ndarray
        A length-``M`` vector of box radii.
    '''
    coords = _as_numpy(coords)
    corners = coords[:, asarray(indices)]          # (D, K+1, M)
    low = corners.min(axis=1)
    high = corners.max(axis=1)
    half = (high - low) / 2.0
    return ((low + high) / 2.0, sqrt((half * half).sum(axis=0)))


def split_cells(centers, bounds):
    '''Places points in the sub-cells of a box's bisection.

    The box is halved along each axis, which makes ``2**D`` sub-cells --- four
    quadrants in two dimensions and eight octants in three --- and each point is
    placed in the one that contains it. This is the single step that a
    quadtree or an octree repeats as it descends, and the reason it is a kernel
    of its own: it is the whole of the work that a C implementation would
    accelerate.

    Parameters
    ----------
    centers : numpy.ndarray
        A ``(D, M)`` matrix of points.
    bounds : numpy.ndarray
        The ``(D, 2)`` box being subdivided.

    Returns
    -------
    cells : numpy.ndarray
        A length-``M`` vector of sub-cell indices, from 0 to ``2**D - 1``. The
        cell whose index has bit *d* set is the upper half along axis *d*.
    '''
    centers = _as_numpy(centers)
    bounds = _as_numpy(bounds)
    if centers.shape[0] != bounds.shape[0]:
        raise ValueError(
            f"the points have dimension {centers.shape[0]}, but the box has"
            f" dimension {bounds.shape[0]}")
    middle = (bounds[:, 0] + bounds[:, 1]) / 2.0
    upper = centers > middle[:, None]
    powers = (1 << arange(centers.shape[0]))[:, None]
    return (upper * powers).sum(axis=0)


def octree_split(centers, bounds):
    '''Places points in the octants of a box's bisection.

    Equivalent to ``split_cells``, with a name that says which of the two
    subdivision structures it belongs to and a check that the space really is
    three-dimensional.

    Parameters
    ----------
    centers : numpy.ndarray
        A ``(3, M)`` matrix of points.
    bounds : numpy.ndarray
        The ``(3, 2)`` box being subdivided.

    Returns
    -------
    cells : numpy.ndarray
        A length-``M`` vector of octant indices, 0 through 7.
    '''
    if _as_numpy(centers).shape[0] != 3:
        raise ValueError("an octree subdivides three-dimensional space")
    return split_cells(centers, bounds)


def quadtree_split(centers, bounds):
    '''Places points in the quadrants of a box's bisection.

    Equivalent to ``split_cells``, with a name that says which of the two
    subdivision structures it belongs to and a check that the space really is
    two-dimensional.

    Parameters
    ----------
    centers : numpy.ndarray
        A ``(2, M)`` matrix of points.
    bounds : numpy.ndarray
        The ``(2, 2)`` box being subdivided.

    Returns
    -------
    cells : numpy.ndarray
        A length-``M`` vector of quadrant indices, 0 through 3.
    '''
    if _as_numpy(centers).shape[0] != 2:
        raise ValueError("a quadtree subdivides two-dimensional space")
    return split_cells(centers, bounds)


# Simplices ##################################################################

def unique_columns(mat):
    '''Returns the unique columns of an integer matrix, in sorted order.

    This is used to derive the unique *k*-simplices of a mesh from its
    higher-order simplices. The result is canonical: the entries within each
    column are sorted, and the columns are sorted lexicographically by their
    contents. Two matrices that contain the same columns in different vertex
    orders therefore produce identical results.

    Parameters
    ----------
    mat : array-like
        A 2-dimensional integer array whose columns are the items to
        deduplicate.

    Returns
    -------
    numpy.ndarray
        An array with the same number of rows as ``mat`` whose columns are the
        unique, row-sorted columns of ``mat`` in lexicographic order.
    '''
    mat = asarray(mat)
    if mat.ndim != 2:
        raise ValueError(f"expected a 2-dimensional matrix, found {mat.ndim}")
    if mat.shape[0] < 1:
        raise ValueError("expected at least one row")
    # Sort the entries within each column, then deduplicate the rows of the
    # transpose, which sorts them lexicographically.
    return unique(sort(mat, axis=0).T, axis=0).T


def unique_coords(coords, return_index=False, return_inverse=False):
    '''Returns the unique columns of a coordinate matrix.

    Parameters
    ----------
    coords : numpy.ndarray or torch.Tensor
        A coordinate matrix of shape ``(D, N)``.
    return_index : bool, optional
        Whether to also return the indices of ``coords`` that yield the unique
        columns. The default is ``False``.
    return_inverse : bool, optional
        Whether to also return the indices that reconstruct ``coords`` from the
        unique columns. The default is ``False``.

    Returns
    -------
    unique : numpy.ndarray or torch.Tensor
        The unique columns of ``coords``.
    index : numpy.ndarray or torch.Tensor, optional
        The indices of the first occurrences of the unique columns; returned
        only when ``return_index`` is ``True``.
    inverse : numpy.ndarray or torch.Tensor, optional
        The indices reconstructing ``coords``; returned only when
        ``return_inverse`` is ``True``.
    '''
    t = checktorch()
    is_tensor = t is not None and isinstance(coords, t.Tensor)
    if is_tensor:
        dev = coords.device
        x = asarray(coords.detach().cpu())
    else:
        x = asarray(coords)
    if x.ndim != 2:
        raise ValueError(
            f"expected a 2-dimensional coordinate matrix, found {x.ndim}D")
    res = unique(x, axis=1,
                 return_index=return_index, return_inverse=return_inverse)
    if not isinstance(res, tuple):
        res = (res,)
    if is_tensor:
        res = tuple(t.from_numpy(r).to(dev) for r in res)
    return res[0] if len(res) == 1 else res
