# -*- coding: utf-8 -*-
###############################################################################
# euclib/ops/_common.py
#
# AI-ASSISTANCE NOTICE
# This file was written with AI assistance and has not yet been carefully
# reviewed by a human. Verify behaviour against the tests.
'''Helpers that more than one operation needs, and that are identical in each.

An operation's own argument checks stay with the operation: a clip, a
raster, and a fit validate different kinds of geometry and say so in different
words. What lives here is the small set of conversions and scalings that are
the same wherever they appear --- where a geometry's data positions are, what
units its coordinates carry, and how large a tolerance is for a set of
positions.
'''

# Dependencies ###############################################################

from __future__ import annotations

from numpy import asarray

from immlib import math as imath, to_array

from ..abc import Geometry, as_query
from ._transfer import positions_of


# Constants ##################################################################

#: The base tolerance operations use when the caller gives none.
DEFAULT_TOLERANCE = 1e-9


# Conversions ################################################################

def units_of(*geometries):
    '''The units a result carries: the first geometry's, if it has any.'''
    for geom in geometries:
        if hasattr(geom.coords, 'units'):
            return geom.coords.units
    return None


def vertices_of(geometry, /):
    '''A geometry's coordinates as bare numbers, detached from any graph.'''
    return to_array(imath.mag(geometry.coords), detach=True)


def points_of(value, /):
    '''The positions a geometry contributes, or a matrix of positions.

    A grid's data lives at its cell centers, a prism mesh's at both of its
    surfaces, and a simplex geometry's at its coordinates. ``positions_of`` is
    the one place that knows the difference, so operations that measure or fit
    positions go through it rather than reading ``coords`` directly.
    '''
    if isinstance(value, Geometry):
        return positions_of(value)
    return as_query(value)


# Graphs #####################################################################

def components(indices, count, /):
    """The connected components of a segment graph, and its adjacency.

    A path's segments name pairs of coordinate indices; a loop or a chain is a
    component in which every vertex has the right degree. The components are
    returned in the order their lowest index is first met, each with the
    adjacency list the caller can test degrees against.
    """
    neighbours = [[] for _ in range(count)]
    for k in range(indices.shape[1]):
        (a, b) = (int(indices[0, k]), int(indices[1, k]))
        if a != b:
            neighbours[a].append(b)
            neighbours[b].append(a)
    seen = set()
    found = []
    for start in range(count):
        if start in seen or not neighbours[start]:
            continue
        component = []
        pending = [start]
        seen.add(start)
        while pending:
            vertex = pending.pop()
            component.append(vertex)
            for other in neighbours[vertex]:
                if other not in seen:
                    seen.add(other)
                    pending.append(other)
        found.append((component, neighbours))
    return found


# Tolerances #################################################################

def scaled_tolerance(points, tolerance=None, /):
    '''A tolerance scaled to the extent of a set of bare positions.

    A tolerance of zero cannot separate a point from a face it lies on, and a
    fixed tolerance is wrong for a mesh that is a micrometer across and wrong
    for one that is a kilometer across. The default here is a small fraction of
    the positions' largest side, with a floor of one so that a tiny set does not
    make the tolerance unrealistically small.
    '''
    if tolerance is not None:
        return float(tolerance)
    if points.size == 0:
        return DEFAULT_TOLERANCE
    span = float((points.max(axis=1) - points.min(axis=1)).max())
    return DEFAULT_TOLERANCE * max(span, 1.0)


# Exports ####################################################################

__all__ = ('DEFAULT_TOLERANCE', 'components', 'points_of', 'scaled_tolerance',
           'units_of', 'vertices_of')
