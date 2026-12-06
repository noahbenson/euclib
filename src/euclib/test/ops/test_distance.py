# -*- coding: utf-8 -*-
###############################################################################
# euclib/test/ops/test_distance.py
#
# AI-ASSISTANCE NOTICE
# This file was written with AI assistance and has not yet been carefully
# reviewed by a human. Verify behaviour against the tests.
'''Tests for the distance operations in ``euclib.ops._distance``.'''

# Dependencies ###############################################################

from __future__ import annotations

from unittest import TestCase

import numpy as np
from numpy import asarray
from numpy import allclose, array, sqrt, stack, zeros

from euclib.utils._pycore import point_simplex_distance, simplexes_separation
from euclib.ops import distance, nearest, positions_of, separation
from euclib.types import (
    Grid, GridTopology, PrismMesh, PrismTopology, SegPath, SegTopology, TriMesh,
    TriTopology, VertexSet, VertexTopology)


# Fixtures ###################################################################

def _square():
    '''The unit square, split along its main diagonal.

    The corners are 0=(0, 0), 1=(1, 0), 2=(0, 1), 3=(1, 1); the triangles are
    {0, 1, 3} and {0, 3, 2}, which tile the square and share the edge 0-3.
    '''
    return TriMesh(array([[0., 1., 0., 1.],
                          [0., 0., 1., 1.]]),
                   TriTopology([[0, 0], [1, 3], [3, 2]]))


def _path():
    '''A path along the x axis, from (0, 0) to (2, 0).'''
    return SegPath(array([[0., 1., 2.], [0., 0., 0.]]),
                   SegTopology([[0, 1], [1, 2]]))


def _points(*pairs):
    '''A point cloud from a sequence of ``(x, y)`` pairs.'''
    return VertexSet(array([[p[0] for p in pairs], [p[1] for p in pairs]]),
                     VertexTopology([list(range(len(pairs)))]))


# Tests ######################################################################

class TestDistance(TestCase):
    '''Tests for ``distance``.'''

    def test_a_position_inside_has_no_distance(self):
        self.assertTrue(allclose(distance(_square(), array([[0.25], [0.25]])),
                                 [0.]))

    def test_a_position_on_the_boundary_has_no_distance(self):
        self.assertTrue(allclose(distance(_square(), array([[0.5], [0.]])),
                                 [0.]))

    def test_a_position_outside_is_measured_to_the_boundary(self):
        # (2, 0) is one unit to the right of the square's right edge.
        self.assertTrue(allclose(distance(_square(), array([[2.], [0.]])),
                                 [1.]))

    def test_a_diagonal_offset_is_measured_to_the_corner(self):
        self.assertTrue(allclose(distance(_square(), array([[2.], [2.]])),
                                 [sqrt(2.0)]))

    def test_distance_to_several_positions(self):
        # Distances from the path to (0, 1), (1, 1), and (3, 1): the last is
        # nearest to the path's end at (2, 0).
        d = distance(_path(), array([[0., 1., 3.], [1., 1., 1.]]))
        self.assertTrue(allclose(d, [1., 1., sqrt(2.0)]))

    def test_distance_from_a_geometry(self):
        other = _points((0., 0.), (0., 2.))
        # The first point is the path's start; the second is two units above
        # the line the path runs along.
        self.assertTrue(allclose(distance(_path(), other), [0., 2.]))

    def test_a_position_inside_a_path_has_no_distance(self):
        self.assertTrue(allclose(distance(_path(), array([[1.], [0.]])), [0.]))

    def test_distance_requires_a_geometry(self):
        with self.assertRaises(TypeError):
            distance('not-a-geometry', array([[0.], [0.]]))

        class HalfGeometry:
            def to_local(self, points):
                return points

        with self.assertRaises(TypeError):
            distance(HalfGeometry(), array([[0.], [0.]]))

    def test_distance_checks_the_dimension(self):
        with self.assertRaises(ValueError):
            distance(_square(), array([[0.], [0.], [0.]]))


class TestNearest(TestCase):
    '''Tests for ``nearest``.'''

    def test_nearest_position_on_a_mesh(self):
        # The nearest position on the square to (2, 0.5) is on its right edge.
        n = nearest(_square(), array([[2.], [0.5]]))
        self.assertTrue(allclose(n, [[1.], [0.5]], atol=1e-12))

    def test_nearest_position_on_a_diagonal_edge(self):
        # The nearest position to (0.75, 0.75) is on the shared diagonal.
        n = nearest(_square(), array([[0.75], [0.75]]))
        self.assertTrue(allclose(n, [[0.75], [0.75]], atol=1e-12))

    def test_nearest_position_on_a_path_clamps_to_an_end(self):
        n = nearest(_path(), array([[-1.], [0.]]))
        self.assertTrue(allclose(n, [[0.], [0.]], atol=1e-12))

    def test_nearest_agrees_with_distance(self):
        query = array([[2.], [0.5], [0.]][:2])
        mesh = _square()
        gap = distance(mesh, query)
        offset = query - nearest(mesh, query)
        self.assertTrue(allclose(gap, (offset * offset).sum(axis=0) ** 0.5,
                                 atol=1e-12))


class TestGeometriesThatAreNotCoordinateMatrices(TestCase):
    '''Distances involving a geometry whose data is not at its coords.

    A grid's coords is an affine matrix, and a prism mesh's data lies on both
    of its surfaces, so a distance must be measured from what `positions_of`
    names rather than from `coords` directly.
    '''

    def _mesh(self):
        '''A square in the z = 0 plane, spanning the unit square.'''
        return TriMesh(array([[0., 1., 0., 1.], [0., 0., 1., 1.],
                              [0., 0., 0., 0.]]),
                       TriTopology([[0, 0], [1, 3], [3, 2]]))

    def _grid(self, lift=0.):
        '''A grid of unit cells, optionally lifted off the plane.'''
        return Grid(array([[1., 0., 0., 0.], [0., 1., 0., 0.],
                           [0., 0., 1., lift], [0., 0., 0., 1.]]),
                    GridTopology((3, 3, 3)))

    def test_distance_from_a_grids_cells(self):
        # One distance per cell, not one per entry of the affine matrix.
        found = distance(self._mesh(), self._grid())
        self.assertEqual(array(found).shape, (27,))
        self.assertTrue(allclose(found,
                                 distance(self._mesh(),
                                          positions_of(self._grid()))))

    def test_the_distance_from_a_lifted_grid(self):
        # The mesh is in the plane z = 0 and the grid five units above it. The
        # cells directly over the square are five, six, and seven units away;
        # a cell offset along x or y is further, because its nearest point on
        # the square is an edge rather than the point below it.
        found = array(distance(self._mesh(), self._grid(5.)))
        self.assertTrue(allclose(found[:3], [5., 6., 7.]))
        # A cell two units along x is one unit past the square's edge.
        self.assertAlmostEqual(float(found[18]), sqrt(1. + 25.))

    def test_distance_to_a_grid(self):
        # The mesh's corners all lie in the grid's first plane.
        self.assertTrue(allclose(distance(self._grid(), self._mesh()),
                                 zeros(4)))

    def test_separation_from_a_grid(self):
        self.assertAlmostEqual(float(separation(self._mesh(), self._grid())),
                               0.)
        self.assertAlmostEqual(
            float(separation(self._mesh(), self._grid(5.))), 5.)

    def test_measuring_from_a_prism_meshs_surfaces(self):
        lower = array([[0., 1., 0.], [0., 0., 1.], [0., 0., 0.]])
        prism = PrismMesh(stack([lower, lower + array([[0.], [0.], [2.]])]),
                          PrismTopology([[0], [1], [2]]))
        # A prism's data lies on both surfaces, so there are two positions per
        # prism corner.
        self.assertEqual(array(distance(self._grid(), prism)).shape, (6,))

    def test_measuring_to_a_prism(self):
        # The prism spans z from 0 to 2; the grid five units up has its cells
        # at z = 5, so the nearest position on the prism is three units away,
        # on its upper surface.
        lower = array([[0., 1., 0.], [0., 0., 1.], [0., 0., 0.]])
        prism = PrismMesh(stack([lower, lower + array([[0.], [0.], [2.]])]),
                          PrismTopology([[0], [1], [2]]))
        found = array(distance(prism, self._grid(5.)))
        self.assertEqual(found.shape, (27,))
        # A cell directly over the prism's first corner is three units above
        # the upper surface; one past the prism's edge is further.
        self.assertAlmostEqual(float(found[0]), 3.)
        self.assertGreater(float(found[18]), 3.)

    def test_measuring_to_a_prism_from_inside_and_below(self):
        lower = array([[0., 1., 0.], [0., 0., 1.], [0., 0., 0.]])
        prism = PrismMesh(stack([lower, lower + array([[0.], [0.], [2.]])]),
                          PrismTopology([[0], [1], [2]]))
        # A position inside the prism has no distance to it.
        self.assertAlmostEqual(
            float(distance(prism, array([[0.2], [0.2], [1.]]))[0]), 0.)
        # A position below it is measured to the lower surface.
        self.assertAlmostEqual(
            float(distance(prism, array([[0.2], [0.2], [-3.]]))[0]), 3.)


class TestSeparation(TestCase):
    '''Tests for ``separation``.'''

    def test_touching_geometries_are_zero_apart(self):
        self.assertTrue(allclose(separation(_square(), _points((0.5, 0.))),
                                 [0.]))

    def test_a_geometry_inside_another_is_zero_apart(self):
        self.assertTrue(allclose(separation(_square(), _points((0.5, 0.5))),
                                 [0.]))

    def test_separated_geometries(self):
        self.assertTrue(allclose(separation(_square(), _points((0.5, 5.))),
                                 [4.]))

    def test_separation_is_the_smallest_distance(self):
        self.assertTrue(
            allclose(separation(_square(), _points((0.5, 5.), (0.5, 2.))),
                     [1.]))

    def test_separated_paths(self):
        other = SegPath(array([[0., 1.], [3., 3.]]), SegTopology([[0], [1]]))
        # The nearest point of the path at y = 0 to either end is its start.
        self.assertTrue(allclose(separation(_path(), other), [3.]))

class TestTheTriangleSeparation(TestCase):
    '''The smallest distance between two triangles.'''

    def _unit(self):
        # The unit triangle in the plane z = 0.
        return array([[0., 1., 0.], [0., 0., 1.], [0., 0., 0.]])

    def test_parallel_triangles_are_their_gap_apart(self):
        a = self._unit()
        for gap in (0.5, 2.0):
            with self.subTest(gap=gap):
                b = a + array([[0.], [0.], [gap]])
                self.assertAlmostEqual(simplexes_separation(a, b), gap, places=12)

    def test_side_by_side_in_a_plane_is_edge_to_edge(self):
        a = self._unit()
        b = a + array([[2.], [0.], [0.]])
        self.assertAlmostEqual(simplexes_separation(a, b), 1.0, places=12)

    def test_a_triangle_through_another_is_no_distance_away(self):
        # A crossing need not put two edges across: here the shared segment
        # ends on the unit triangle's edge and inside the vertical one.
        a = self._unit()
        b = array([[0.3, 0.3, 0.3], [0.2, 0.2, 0.6], [-1., 1., 1.]])
        self.assertEqual(simplexes_separation(a, b), 0.0)
        # ...and lifted clear of the plane, it is a unit away.
        self.assertAlmostEqual(
            simplexes_separation(a, b + array([[0.], [0.], [2.]])), 1.0,
            places=12)

    def test_a_triangle_is_no_distance_from_itself(self):
        a = self._unit()
        self.assertEqual(simplexes_separation(a, a), 0.0)

    def test_separation_sees_an_edge_that_the_vertices_do_not(self):
        # A big triangle whose lower edge runs through a small one: every vertex
        # of it is far away, and the two meet.
        a = TriMesh(array([[0., 1., 0.], [0., 0., 1.], [0., 0., 0.]]),
                    TriTopology([[0], [1], [2]]))
        b = TriMesh(array([[-10., 10., 0.], [0.3, 0.3, 10.], [0., 0., 0.]]),
                    TriTopology([[0], [1], [2]]))
        # They meet, so the distance is zero to within rounding.
        self.assertLess(float(separation(a, b)), 1e-12)
        self.assertGreater(float(np.amin(distance(a, b))), 8.0)
        # Lifted clear of the plane by a unit, it is a unit away.
        lifted = TriMesh(asarray(b.coords) + array([[0.], [0.], [1.]]),
                         TriTopology(b.topo.indices))
        self.assertAlmostEqual(float(separation(a, lifted)), 1.0, places=9)

class TestTheSimplexSeparation(TestCase):
    '''The smallest distance between two simplices of any order.'''

    def _unit(self):
        return array([[0., 1., 0.], [0., 0., 1.], [0., 0., 0.]])

    def test_a_segment_through_a_triangle_is_no_distance_away(self):
        a = self._unit()
        through = array([[0.3, 0.3], [0.3, 0.3], [-1., 1.]])
        self.assertLess(simplexes_separation(a, through), 1e-12)
        self.assertAlmostEqual(
            simplexes_separation(a, through + array([[0.], [0.], [2.]])), 1.0,
            places=12)

    def test_a_corner_is_a_simplex_of_order_zero(self):
        # "Any order" includes a 0-simplex: one corner, with no edge for the
        # barycentric search to work from, is still a distance away.
        corner = array([[0.], [0.], [0.]])
        self.assertAlmostEqual(
            point_simplex_distance(array([3., 4., 0.]), corner), 5.0,
            places=12)
        # A corner on a segment is no distance from it, and a corner clear of
        # a triangle is as far away as the nearest point of the triangle.
        self.assertEqual(
            simplexes_separation(corner, array([[0., 3.], [0., 4.], [0., 0.]])),
            0.0)
        self.assertAlmostEqual(
            simplexes_separation(
                corner, array([[0., 1., 0.], [0., 0., 1.], [2., 2., 2.]])),
            2.0, places=12)

    def test_two_segments(self):
        one = array([[0., 1.], [0., 0.], [0., 0.]])
        # Skew to it, and crossing it.
        self.assertAlmostEqual(
            simplexes_separation(one, array([[0., 0.], [0., 0.], [1., 1.]])),
            1.0, places=12)
        self.assertLess(simplexes_separation(
            one, array([[0.5, 0.5], [-1., 1.], [0., 0.]])), 1e-12)

    def test_two_tetrahedra(self):
        t = array([[0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]])
        # A small one well inside, and the same lifted two clear in z --- whose
        # distance is from the unit tetrahedron's apex to its nearest corner.
        small = t * 0.1 + array([[0.05], [0.05], [0.05]])
        self.assertLess(simplexes_separation(t, small), 1e-12)
        self.assertAlmostEqual(
            simplexes_separation(t, small + array([[0.], [0.], [2.]])),
            (0.05 ** 2 + 0.05 ** 2 + 1.05 ** 2) ** 0.5, places=12)

    def test_separation_uses_them(self):
        # A path whose two ends are far away and whose middle runs through a
        # triangle mesh.
        mesh = TriMesh(array([[0., 1., 0.], [0., 0., 1.], [0., 0., 0.]]),
                       TriTopology([[0], [1], [2]]))
        path = SegPath(array([[-10., 10.], [0.3, 0.3], [0., 0.]]),
                       SegTopology([[0], [1]]))
        self.assertLess(float(separation(mesh, path)), 1e-12)
        self.assertGreater(float(np.amin(distance(mesh, path))), 8.0)

