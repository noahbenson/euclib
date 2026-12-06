# -*- coding: utf-8 -*-
###############################################################################
# euclib/ops/_distance.py
#
# AI-ASSISTANCE NOTICE
# This file was written with AI assistance and has not yet been carefully
# reviewed by a human. Verify behaviour against the tests.
'''Distances between geometries and positions.

Locating a position within a geometry is the primitive that distances are built
from: ``Geometry.to_local`` already answers every position with the nearest
position on the geometry, so a distance is the length of the difference between
a position and its image under that lookup.

A distance is computed through the geometry's own ``to_local``, so it uses the
spatial index when the geometry has one and examines every simplex otherwise.
``separation`` also measures each element of a second simplex geometry against
the nearby elements of the first, so a pair of meshes that approach between
their vertices is handled.
'''

# Dependencies ###############################################################

from __future__ import annotations

from ._common import points_of as _points_of

from numpy import asarray

from immlib import math as imath

from ..abc import SimplexGeometry


# Helpers ####################################################################

def _check_source(a, /):
    '''Checks that a geometry may be measured to.

    Parameters
    ----------
    a : object
        The geometry to measure to.

    Raises
    ------
    TypeError
        If it provides neither ``to_local`` nor ``to_global``.
    '''
    if not (hasattr(a, 'to_local') and hasattr(a, 'to_global')):
        raise TypeError(f"expected a Geometry; found {type(a)}")


def _check_dim(geom, points, /):
    '''Checks that a set of positions matches a geometry's dimension.'''
    dim = getattr(geom, 'dim', None)
    if dim is not None and int(points.shape[0]) != int(dim):
        raise ValueError(
            f"{type(geom).__name__} occupies {dim}-dimensional space, but the"
            f" positions given have dimension {points.shape[0]}")


def _norm(diff, /):
    '''Returns the length of each column of a difference matrix.'''
    return imath.sqrt(imath.sum(diff * diff, axis=0))


# Operations #################################################################

def distance(a, b, /):
    '''Returns the distance from each position of ``b`` to the geometry ``a``.

    A position inside the geometry has distance zero, because it is its own
    nearest point; a position outside is measured to the nearest point on the
    geometry, so nothing is ever extrapolated.

    Parameters
    ----------
    a : Geometry
        The geometry to measure to.
    b : Geometry or array-like
        The positions to measure from. A geometry contributes its data
        positions, as ``positions_of`` defines them.

    Returns
    -------
    array-like
        A length-``Q`` vector of distances, one per position in ``b``.

    Examples
    --------
    >>> import numpy as np
    >>> from euclib.types import TriMesh, TriTopology
    >>> mesh = TriMesh(np.array([[0., 1., 0.], [0., 0., 1.]]),
    ...                TriTopology([[0], [1], [2]]))
    >>> # The triangle spans the axes, so (0.25, 0.25) is on it and
    >>> # (0.75, 0.75) is off its hypotenuse x + y = 1, by sqrt(2) / 4.
    >>> distances = distance(mesh, np.array([[0.25, 0.75], [0.25, 0.75]]))
    >>> float(distances[0])
    0.0
    >>> round(float(distances[1]), 6)
    0.353553
    '''
    _check_source(a)
    points = _points_of(b)
    _check_dim(a, points)
    near = a.to_global(a.to_local(points))
    return _norm(points - near)


def nearest(a, b, /):
    '''Returns the nearest position on the geometry ``a`` to each of ``b``.

    Parameters
    ----------
    a : Geometry
        The geometry to search.
    b : Geometry or array-like
        The positions to search for. A geometry contributes its data
        positions, as ``positions_of`` defines them.

    Returns
    -------
    array-like
        A ``(D, Q)`` matrix of the nearest positions on ``a``.
    '''
    _check_source(a)
    points = _points_of(b)
    _check_dim(a, points)
    return a.to_global(a.to_local(points))


def separation(a, b, /):
    '''Returns the smallest distance between two geometries.

    The distance is measured from the positions of ``b`` to the geometry ``a``,
    and then, when ``b`` is a simplex geometry of order one or more, from each
    element of ``b`` to the nearby elements of ``a``. The second pass is what
    finds an approach between vertices; it examines only the elements of ``a``
    near each of ``b``'s, using the geometry's spatial index.

    Parameters
    ----------
    a : Geometry
        The geometry to measure to.
    b : Geometry or array-like
        The geometry or positions to measure from.

    Returns
    -------
    array-like
        The smallest distance.
    '''
    # amin is the plain reduction; imath.min returns the value together with
    # its index, as torch's does.
    best = imath.amin(distance(a, b), axis=0)
    if isinstance(b, SimplexGeometry) and b.order >= 1:
        # A point cloud's elements are single vertices, which have no interior:
        # its positions are already the whole answer.
        best = _elements_apart(a, b, best)
    return best


def _elements_apart(a, b, best, /):
    '''The smallest distance from ``b``'s elements to ``a``'s.

    A mesh can pass closer to another between its vertices than at any of them,
    so the positions are not enough: every element of ``b`` is measured against
    the elements of ``a`` near it. Only the near ones, because `_nearby` gives
    them from the geometry's own index and a mesh of a few thousand elements has
    too many pairs to take one at a time.

    `best` is the answer the positions gave, which is an upper bound and so is
    the radius the search may stop at.
    '''
    from ._intersect import _nearby
    from ..utils._pycore import simplexes_separation
    if not isinstance(a, SimplexGeometry) or a.order < 1:
        # Only a simplex geometry of order one or more has elements to measure
        # between; a grid's or a point cloud's positions are the answer.
        return best
    here = asarray(b.coords)[:, b.topo.indices]        # (D, K+1, M)
    there = asarray(a.coords)[:, a.topo.indices]       # (D, L+1, N)
    (dim, _, count) = here.shape
    for m in range(count):
        corners = here[:, :, m]
        centre = corners.mean(axis=1)
        # The element's own reach, so that a candidate whose centre is further
        # than `best` but whose corners are not is still examined.
        reach = float((((corners - centre.reshape(dim, 1)) ** 2).sum(axis=0)
                       ).max() ** 0.5)
        for n in _nearby(a, centre, float(best) + reach):
            got = simplexes_separation(corners, there[:, :, n])
            if got < best:
                best = got
        if best == 0.0:
            return 0.0
    return best


# Exports ####################################################################

__all__ = ('distance', 'nearest', 'separation')
