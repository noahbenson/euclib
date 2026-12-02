# -*- coding: utf-8 -*-
###############################################################################
# euclib/ops/__init__.py
#
# AI-ASSISTANCE NOTICE
# This file was written with AI assistance and has not yet been carefully
# reviewed by a human. Verify behaviour against the tests.
'''Geometric operations over ``euclib`` objects.

The functions in this subpackage take geometries and answer questions about
them --- how far apart they are, where they meet, what line or plane their
points lie nearest --- without adding to the types themselves. They are
exported as functions rather than as methods so that an operation can be
extended to a new pair of types without changing either type.
'''

# Dependencies ###############################################################

from __future__ import annotations

from ._axes import (
    minimum_volume_bounding_box, oriented_bounding_box, principal_axes)
from ._boolean import (
    boolean_difference, boolean_intersection, boolean_union)
from ._clip import clip, section
from ._transfer import positions_of, sample, transfer
from ._hull import convex_hull
from ._intersect import (
    contains, integrate, mesh_intersections, path_crossings,
    path_intersections, ray_crossings, tolerance_of, voxel_intersections,
    voxel_segment_intersections, voxel_surface_intersections)
from ._raster import rasterize
from ._remesh import merge_colinear, subdivide
from ._distance import distance, nearest, separation
from ._fit import fit_line, fit_plane
from ._geodesic import geodesic
from ._smooth import smooth
from ._stream import streamlines


# Exports ####################################################################

__all__ = ('distance', 'nearest', 'separation', 'fit_line', 'fit_plane',
           'principal_axes', 'oriented_bounding_box',
           'minimum_volume_bounding_box', 'convex_hull',
           'boolean_union', 'boolean_intersection', 'boolean_difference',
           'clip', 'section', 'subdivide', 'merge_colinear', 'rasterize',
           'geodesic', 'smooth', 'streamlines',
           'positions_of', 'sample', 'transfer',
           'path_crossings', 'path_intersections', 'contains',
           'tolerance_of', 'voxel_intersections',
           'voxel_surface_intersections', 'voxel_segment_intersections',
           'integrate', 'ray_crossings', 'mesh_intersections')
