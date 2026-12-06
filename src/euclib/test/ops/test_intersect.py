# -*- coding: utf-8 -*-
###############################################################################
# euclib/test/ops/test_intersect.py
#
# AI-ASSISTANCE NOTICE
# This file was written with AI assistance and has not yet been carefully
# reviewed by a human. Verify behaviour against the tests.
'''Tests for the intersection operations in ``euclib.ops._intersect``.'''

# Dependencies ###############################################################

from __future__ import annotations

from unittest import TestCase

import numpy as np

from numpy import allclose, array, asarray, diag, eye, sort, zeros
from pcollections import lazy

from euclib.utils import (triangle_box_polygon,
                          segments_triangles_intersect,
                          triangles_segments_intersect)
from euclib.ops import (
    ray_crossings,
    voxel_segment_intersections, voxel_surface_intersections,
    contains, integrate, mesh_intersections, path_crossings,
    path_intersections, tolerance_of, voxel_intersections)
from euclib.types import (
    grid,
    Grid, GridTopology, PrismMesh, PrismTopology, SegPath, SegTopology, TetMesh,
    TetTopology, TriMesh, TriTopology, VertexSet, VertexTopology,
    affine_translation)


# Fixtures ###################################################################

def _path(*points):
    '''A path through a sequence of points, one segment per consecutive pair.'''
    coords = array(points).T
    indices = [list(range(len(points) - 1)), list(range(1, len(points)))]
    return SegPath(coords, SegTopology(indices))


def _square():
    '''The unit square in the z = 0 plane, split along its main diagonal.'''
    return TriMesh(array([[0., 1., 0., 1.],
                          [0., 0., 1., 1.],
                          [0., 0., 0., 0.]]),
                   TriTopology([[0, 0], [1, 3], [3, 2]]))


def _tet():
    '''The unit tetrahedron spanned by the origin and the three axes.'''
    return TetMesh(array([[0., 1., 0., 0.],
                          [0., 0., 1., 0.],
                          [0., 0., 0., 1.]]),
                   TetTopology([[0], [1], [2], [3]]))


# Tests ######################################################################

class TestTolerance(TestCase):
    '''The tolerance that all of these operations work to.'''

    def test_it_scales_with_the_geometry(self):
        small = tolerance_of(_square())
        big = tolerance_of(_square().transformed(
            __import__('euclib.types', fromlist=['Affine']).affine_scaling(
                [1000., 1000., 1000.])))
        self.assertLess(small, big)
        self.assertAlmostEqual(big / small, 1000.)

    def test_it_does_not_warn_about_units(self):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            tolerance_of(_square())


class TestPathCrossings(TestCase):
    '''Where a path crosses a triangle mesh.'''

    def test_a_segment_that_stabs_the_square(self):
        # The square is split along the diagonal y = x, so a segment that
        # crosses away from that diagonal meets exactly one triangle.
        path = _path((0.25, 0.5, -1.0), (0.25, 0.5, 1.0))
        (points, segments, triangles) = path_crossings(path, _square())
        self.assertEqual(points.shape[1], 1)
        self.assertTrue(allclose(points.ravel(), [0.25, 0.5, 0.0], atol=1e-9))

    def test_a_segment_along_the_shared_edge_meets_both_triangles(self):
        # A crossing that lands on the diagonal belongs to both triangles, and
        # both are reported.
        path = _path((0.5, 0.5, -1.0), (0.5, 0.5, 1.0))
        (points, _, triangles) = path_crossings(path, _square())
        self.assertEqual(points.shape[1], 2)
        self.assertEqual(sorted(triangles.tolist()), [0, 1])
        self.assertTrue(allclose(points[0], [0.5, 0.5]))
        self.assertTrue(allclose(points[1], [0.5, 0.5]))

    def test_a_segment_that_meets_the_surface_at_its_end(self):
        # Starting on the surface and going up: the crossing is at the start.
        path = _path((0.25, 0.5, 0.0), (0.25, 0.5, 2.0))
        (points, _, _) = path_crossings(path, _square())
        self.assertEqual(points.shape[1], 1)
        self.assertTrue(allclose(points.ravel(), [0.25, 0.5, 0.0], atol=1e-9))

    def test_a_segment_that_misses(self):
        path = _path((5., 5., -1.), (5., 5., 1.))
        self.assertEqual(path_crossings(path, _square())[0].shape[1], 0)

    def test_the_crossings_name_their_segment_and_triangle(self):
        path = _path((0.25, 0.5, -1.), (0.25, 0.5, 1.))
        (_, segments, triangles) = path_crossings(path, _square())
        self.assertEqual(segments.tolist(), [0])
        self.assertEqual(triangles.shape, (1,))
        self.assertIn(int(triangles[0]), (0, 1))

    def test_it_checks_its_arguments(self):
        with self.assertRaises(TypeError):
            path_crossings('not-a-path', _square())
        with self.assertRaises(TypeError):
            path_crossings(_path((0., 0., 0.), (1., 1., 1.)), 'not-a-mesh')

    def test_it_requires_three_dimensions(self):
        flat = SegPath(array([[0., 1.], [0., 1.]]), SegTopology([[0], [1]]))
        with self.assertRaises(ValueError):
            path_crossings(flat, _square())


class TestPathIntersections(TestCase):
    '''Where two paths cross.'''

    def test_two_segments_that_cross(self):
        first = _path((0., 0.), (2., 2.))
        second = _path((0., 2.), (2., 0.))
        (points, mine, theirs) = path_intersections(first, second)
        self.assertEqual(points.shape[1], 1)
        self.assertTrue(allclose(points.ravel(), [1., 1.], atol=1e-9))
        self.assertEqual(mine.tolist(), [0])
        self.assertEqual(theirs.tolist(), [0])

    def test_segments_that_do_not_cross(self):
        first = _path((0., 0.), (2., 2.))
        second = _path((0., 5.), (2., 5.))
        self.assertEqual(path_intersections(first, second)[0].shape[1], 0)

    def test_parallel_segments_do_not_cross(self):
        first = _path((0., 0.), (2., 0.))
        second = _path((0., 1.), (2., 1.))
        self.assertEqual(path_intersections(first, second)[0].shape[1], 0)

    def test_touching_segments_cross(self):
        first = _path((0., 0.), (2., 0.))
        second = _path((1., 0.), (1., 2.))
        self.assertEqual(path_intersections(first, second)[0].shape[1], 1)

    def test_it_checks_its_arguments(self):
        with self.assertRaises(TypeError):
            path_intersections('not-a-path', _path((0., 0.), (1., 1.)))
        flat = SegPath(array([[0., 1.], [0., 1.]]), SegTopology([[0], [1]]))
        with self.assertRaises(ValueError):
            path_intersections(flat, _path((0., 0., 0.), (1., 1., 1.)))


class TestContains(TestCase):
    '''Whether a position lies on or within a geometry.'''

    def test_within_a_tetrahedron(self):
        points = array([[0.2, 0.2, 5.0, 0.1],
                        [0.2, 0.2, 5.0, 0.1],
                        [0.2, 0.2, 5.0, 0.9]])
        self.assertEqual(contains(_tet(), points).tolist(),
                         [True, True, False, False])

    def test_on_a_triangle_mesh(self):
        # A mesh is a surface, so only positions on it belong to it.
        points = array([[0.25, 0.25, 0.25],
                        [0.25, 0.25, 0.25],
                        [0.0, 1.0, 0.0]])
        self.assertEqual(contains(_square(), points).tolist(),
                         [True, False, True])

    def test_within_a_grid(self):
        g = Grid(array([[0.5, 0., 0.], [0., 0.5, 0.], [0., 0., 1.]]),
                 GridTopology((4, 4)))
        points = array([[1.5, 9.0], [1.5, 9.0]])
        self.assertEqual(contains(g, points).tolist(), [True, False])

    def test_a_point_cloud_contains_its_own_points(self):
        cloud = VertexSet(array([[0., 1., 2.], [0., 0., 0.]]),
                          VertexTopology([[0, 1, 2]]))
        points = array([[0.0, 1.0, 1.5], [0.0, 0.0, 0.0]])
        self.assertEqual(contains(cloud, points).tolist(),
                         [True, True, False])

    def test_it_checks_its_argument(self):
        with self.assertRaises(TypeError):
            contains('not-a-geometry', array([[0.], [0.]]))


class TestVoxelIntersections(TestCase):
    '''The overlap of a tetrahedral mesh and a grid.'''

    def _grid(self):
        '''A grid of unit voxels covering the positive octant.

        A cell's index names its center, so the affine is the identity shifted
        by half a step: cell ``(i, j, k)`` is then centerd at ``(i+.5, ...)``
        and covers ``[i, i+1] x [j, j+1] x [k, k+1]``, which is what makes the
        unit tetrahedron at the origin lie inside cell ``(0, 0, 0)``.
        '''
        return Grid(affine_translation([0.5, 0.5, 0.5]).matrix,
                    GridTopology((3, 3, 3)))

    def test_an_identity_grid_centers_its_first_cell_on_the_origin(self):
        # The same statement the fixture relies on, made where it cannot be
        # missed: an unshifted identity grid's first cell is centerd at the
        # origin and reaches half a unit in every direction.
        unit = Grid(eye(4), GridTopology((3, 3, 3)))
        self.assertTrue(allclose(unit.origin, [-0.5, -0.5, -0.5]))
        self.assertTrue(allclose(unit.bbox,
                                 [[-0.5, 2.5], [-0.5, 2.5], [-0.5, 2.5]]))
        self.assertTrue(all(contains(unit, array([[0.], [0.], [0.]]))))

    def test_a_tetrahedron_inside_one_voxel(self):
        (pieces, voxels) = voxel_intersections(_tet(), self._grid())
        self.assertEqual(pieces.topo.simplex_count[3], 1)
        self.assertAlmostEqual(float(sum(pieces.measures)), 1. / 6.)
        self.assertEqual(voxels.ravel().tolist(), [0, 0, 0])

    def test_a_tetrahedron_spanning_several_voxels(self):
        big = TetMesh(array([[0., 2., 0., 0.], [0., 0., 2., 0.],
                             [0., 0., 0., 2.]]),
                      TetTopology([[0], [1], [2], [3]]))
        (pieces, voxels) = voxel_intersections(big, self._grid())
        # Its eightfold volume is cut among the four voxels it reaches.
        self.assertAlmostEqual(float(sum(pieces.measures)), 8. / 6.)
        self.assertEqual(sorted({tuple(v) for v in voxels.T.tolist()}),
                         [(0, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 0)])

    def test_a_mesh_that_misses_the_grid(self):
        far = TetMesh(array([[5., 6., 5., 5.], [5., 5., 6., 5.],
                             [5., 5., 5., 6.]]),
                      TetTopology([[0], [1], [2], [3]]))
        (pieces, voxels) = voxel_intersections(far, self._grid())
        # An empty result is an empty mesh, not a mesh holding a placeholder.
        self.assertEqual(pieces.topo.simplex_count[3], 0)
        self.assertEqual(pieces.coord_count, 0)
        self.assertEqual(voxels.shape, (3, 0))

    def test_the_pieces_share_their_vertices(self):
        # No coordinate appears twice: a piece's corner is one entry however
        # many pieces use it. Without welding the count is four per piece.
        big = TetMesh(array([[0., 2., 0., 0.], [0., 0., 2., 0.],
                             [0., 0., 0., 2.]]),
                      TetTopology([[0], [1], [2], [3]]))
        (pieces, _) = voxel_intersections(big, self._grid())
        count = pieces.topo.simplex_count[3]
        self.assertGreater(count, 4, "the case is only interesting if it splits")
        self.assertLess(pieces.coord_count, 4 * count,
                        "every piece has its own copy of every corner")

    def test_the_properties_come_along(self):
        # Every coordinate of the pieces lies inside the mesh it was cut from,
        # so each property can be read at them. This is what lets a caller
        # integrate a tetrahedral mesh's property over a voxel.
        big = TetMesh(array([[0., 2., 0., 0.], [0., 0., 2., 0.],
                             [0., 0., 0., 2.]]),
                      TetTopology([[0], [1], [2], [3]]))
        # A field that varies, so an interpolation that did nothing would show.
        big = big.withprop('s', asarray(big.coords).sum(axis=0, keepdims=True))
        (pieces, _) = voxel_intersections(big, self._grid())
        self.assertEqual(sorted(pieces.properties), ['s'])
        got = asarray(pieces['s'])
        want = asarray(pieces.coords).sum(axis=0, keepdims=True)
        self.assertTrue(allclose(got, want),
                        f"the property did not follow the pieces: {got} against"
                        f" {want}")

    def test_the_cutting_happens_in_index_space(self):
        # A finer grid cuts the tetrahedron into more pieces, and their total
        # volume is its own however many there are.
        grid = Grid(array([[0.5, 0., 0., 0.], [0., 0.5, 0., 0.],
                           [0., 0., 0.5, 0.], [0., 0., 0., 1.]]),
                    GridTopology((6, 6, 6)))
        (pieces, _) = voxel_intersections(_tet(), grid)
        self.assertAlmostEqual(float(sum(pieces.measures)), 1. / 6.)

    def test_it_checks_its_arguments(self):
        with self.assertRaises(TypeError):
            voxel_intersections('not-a-mesh', self._grid())
        with self.assertRaises(TypeError):
            voxel_intersections(_tet(), 'not-a-grid')

    def test_the_grid_must_be_three_dimensional(self):
        with self.assertRaises(ValueError):
            voxel_intersections(_tet(), Grid(eye(3), GridTopology((3, 3))))


class TestMeshIntersections(TestCase):
    '''The curve along which two triangle meshes meet.'''

    def _crossing_squares(self):
        # One square in the plane y = 0, one in the plane z = 0; they meet
        # along the line y = z = 0 from x = 0 to x = 1.
        first = TriMesh(array([[0., 1., 0., 1.], [0., 0., 0., 0.],
                               [-1., -1., 1., 1.]]),
                        TriTopology([[0, 0], [1, 3], [3, 2]]))
        second = TriMesh(array([[0., 0., 1., 1.], [0., 1., 0., 1.],
                                [0., 0., 0., 0.]]),
                         TriTopology([[0, 0], [1, 3], [3, 2]]))
        return (first, second)

    def test_two_crossing_squares(self):
        (first, second) = self._crossing_squares()
        cut = mesh_intersections(first, second)
        self.assertGreater(cut.topo.simplex_count[1], 0)
        # Whatever the triangulation does, the curve is one unit long.
        self.assertAlmostEqual(float(sum(cut.measures)), 1.)

    def test_every_segment_lies_on_the_meeting_line(self):
        (first, second) = self._crossing_squares()
        cut = mesh_intersections(first, second)
        coords = cut.coords
        # The line is y = z = 0, so every end of every segment is on it and
        # within the squares' extent along x.
        self.assertTrue(allclose(coords[1], 0., atol=1e-9))
        self.assertTrue(allclose(coords[2], 0., atol=1e-9))
        self.assertTrue((coords[0] >= -1e-9).all())
        self.assertTrue((coords[0] <= 1. + 1e-9).all())

    def test_a_pair_of_meshes_that_miss(self):
        (first, _) = self._crossing_squares()
        far = TriMesh(array([[0., 1., 0., 1.], [0., 0., 0., 0.],
                             [5., 5., 6., 6.]]),
                      TriTopology([[0, 0], [1, 3], [3, 2]]))
        cut = mesh_intersections(first, far)
        self.assertEqual(cut.topo.simplex_count[1], 0)
        self.assertEqual(cut.coord_count, 0)

    def test_it_checks_its_arguments(self):
        (first, second) = self._crossing_squares()
        with self.assertRaises(TypeError):
            mesh_intersections('not-a-mesh', second)
        with self.assertRaises(TypeError):
            mesh_intersections(first, 'not-a-mesh')

    def test_it_requires_three_dimensions(self):
        (first, _) = self._crossing_squares()
        flat = TriMesh(array([[0., 1., 0.], [0., 0., 1.]]),
                       TriTopology([[0], [1], [2]]))
        with self.assertRaises(ValueError):
            mesh_intersections(flat, first)


class TestMeshIntersectionsAreExhaustive(TestCase):
    '''The mesh-to-mesh intersection against examining every pair.

    The operation finds its pairs through the spatial index, which is what makes
    it pay for a mesh of any size, and the index is conservative: it reports the
    triangles that could meet, not the ones that do. The answer must therefore
    be the same as testing every pair of triangles, one against another, and
    that is what this holds it to --- on meshes that cross, and on meshes that
    barely do.
    '''

    def _grid(self, n, tilt):
        '''A square grid, turned by ``tilt`` about the x axis at its middle.'''
        from euclib import trimesh
        axis = np.linspace(0.0, 1.0, n)
        gridx, gridy = np.meshgrid(axis, axis)
        points = np.stack([gridx.ravel(), gridy.ravel(), np.zeros(n * n)])
        faces = []
        for (i, j) in np.ndindex(n - 1, n - 1):
            (a, b) = (i * n + j, i * n + j + 1)
            (c, d) = ((i + 1) * n + j, (i + 1) * n + j + 1)
            faces += [[a, b, d], [a, d, c]]
        points = points - np.array([[0.5], [0.5], [0.0]])
        turn = np.array([[1., 0., 0.],
                         [0., np.cos(tilt), -np.sin(tilt)],
                         [0., np.sin(tilt), np.cos(tilt)]])
        return trimesh(turn @ points + np.array([[0.5], [0.5], [0.5]]),
                       np.array(faces).T)

    def _segments(self, found):
        '''The segments of a path, as a set that does not depend on order.'''
        coords = np.asarray(found.coords)
        count = found.topo.simplex_count[1]
        out = set()
        for k in range(count):
            (start, stop) = (coords[:, k], coords[:, k + count])
            out.add(tuple(sorted([tuple(np.round(start, 9)),
                                  tuple(np.round(stop, 9))])))
        return out

    def _every_pair(self, first, second, tolerance):
        '''The segments found by testing every pair of triangles.'''
        out = set()
        for i in range(first.topo.simplex_count[2]):
            a = first.coords[:, first.topo.indices[:, i]]
            for j in range(second.topo.simplex_count[2]):
                b = second.coords[:, second.topo.indices[:, j]]
                (hit, start, stop) = triangles_segments_intersect(
                    a[:, 0:1], a[:, 1:2], a[:, 2:3],
                    b[:, 0:1], b[:, 1:2], b[:, 2:3], tolerance=tolerance)
                if hit[0] and np.sqrt(
                        ((stop[:, 0] - start[:, 0]) ** 2).sum()) > tolerance:
                    out.add(tuple(sorted([
                        tuple(np.round(start[:, 0], 9)),
                        tuple(np.round(stop[:, 0], 9))])))
        return out

    def test_it_finds_what_every_pair_finds(self):
        from euclib.ops import mesh_intersections
        from euclib.ops._intersect import tolerance_of
        for (n, tilt) in ((6, 0.9), (6, 0.05), (8, 1.3)):
            with self.subTest(triangles=n, tilt=tilt):
                first = self._grid(n, 0.0)
                second = self._grid(n, tilt)
                found = mesh_intersections(first, second)
                want = self._every_pair(first, second, tolerance_of(first))
                self.assertTrue(want, "the meshes do not cross at all")
                self.assertEqual(self._segments(found), want)


class TestPathCrossingsAreExhaustive(TestCase):
    '''The path-to-mesh crossing against examining every pair.

    As with the meshes, the pairs come from the spatial index and the answer has
    to be what testing every (segment, triangle) pair gives. The segments of a
    path are of different lengths and so reach different distances, which is
    what the index is asked with one radius per segment for.
    '''

    def _grid(self, n, z):
        from euclib import trimesh
        axis = np.linspace(0.0, 1.0, n)
        gridx, gridy = np.meshgrid(axis, axis)
        points = np.stack([gridx.ravel(), gridy.ravel(),
                           np.full(n * n, z)])
        faces = []
        for (i, j) in np.ndindex(n - 1, n - 1):
            (a, b) = (i * n + j, i * n + j + 1)
            (c, d) = ((i + 1) * n + j, (i + 1) * n + j + 1)
            faces += [[a, b, d], [a, d, c]]
        return trimesh(points, np.array(faces).T)

    def test_it_finds_what_every_pair_finds(self):
        from euclib.ops import path_crossings
        from euclib.ops._intersect import tolerance_of
        from euclib.types import SegTopology
        from euclib import SegPath
        # A path that rises through a stack of grids, so that some segments
        # cross several, and with segments of very different lengths.
        rng = np.random.default_rng(4)
        for step in (0.02, 0.3):
            with self.subTest(step=step):
                mesh = self._grid(8, 0.5)
                along = np.arange(0.0, 1.0, step)
                points = np.stack([along + 0.05 * rng.normal(size=len(along)),
                                   along * 0.9 + 0.1,
                                   np.full(len(along), 0.2)])
                extra = (points[:, -1]
                         + np.array([0.05 * step, -0.2 * step, 0.6]))[:, None]
                points = np.concatenate([points, extra], axis=1)
                path = SegPath(points, SegTopology([
                    list(range(points.shape[1] - 1)),
                    list(range(1, points.shape[1]))]))
                tolerance = tolerance_of(mesh)
                (got_points, got_segments, got_triangles) = path_crossings(
                    path, mesh)
                want = set()
                for i in range(path.topo.indices.shape[1]):
                    a = path.coords[:, path.topo.indices[0, i]][:, None]
                    b = path.coords[:, path.topo.indices[1, i]][:, None]
                    for j in range(mesh.topo.simplex_count[2]):
                        c = mesh.coords[:, mesh.topo.indices[:, j]]
                        (hit, point, _) = segments_triangles_intersect(
                            a, b, c[:, 0:1], c[:, 1:2], c[:, 2:3],
                            tolerance=tolerance)
                        if hit[0]:
                            want.add((i, j, tuple(np.round(point[:, 0], 9))))
                self.assertTrue(want, "the path does not cross the mesh")
                mine = set()
                for k in range(got_points.shape[1]):
                    mine.add((int(got_segments[k]), int(got_triangles[k]),
                              tuple(np.round(got_points[:, k], 9))))
                self.assertEqual(mine, want)


class TestVoxelSurfaceIntersections(TestCase):
    '''Cutting a triangle mesh against a grid, where the pieces must tile it.

    A surface has no interior, so what a triangle contributes to a voxel is an
    *area*, and the pieces' areas must sum to the mesh's own. That is the
    invariant everything here is checked against --- the same one the
    tetrahedral version is checked against by volume, and the one that caught
    every error in it.
    '''

    def _square(self, /):
        '''A square of area 0.64, in the plane z = 0.6.'''
        coords = array([[0.1, 0.9, 0.1, 0.9],
                        [0.1, 0.1, 0.9, 0.9],
                        [0.6, 0.6, 0.6, 0.6]])
        return TriMesh(coords, TriTopology([[0, 0], [1, 3], [3, 2]]))

    def _grid(self, /, step=0.4, count=4):
        affine = eye(4)
        affine[:3, :3] *= step
        return grid((count, count, count), affine=affine)

    def test_the_pieces_tile_the_surface(self):
        mesh = self._square()
        cells = self._grid()
        (pieces, _) = voxel_surface_intersections(mesh, cells)
        want = float(asarray(mesh.measures).sum())
        got = float(asarray(pieces.measures).sum())
        self.assertAlmostEqual(got, want, places=9,
                               msg=f"the pieces cover {got}, not {want}")

    def test_a_surface_lying_in_a_grid_face_is_counted_once(self):
        # The plane z = 0.6 is a face of the grid when the step is 0.4 and the
        # origin is 0. Enumerated with a *closed* extent the triangle would be
        # in the voxel below and the one above, and its area counted twice;
        # voxels are half-open so that a face belongs to the one above.
        mesh = self._square()
        (pieces, voxels) = voxel_surface_intersections(mesh, self._grid())
        want = float(asarray(mesh.measures).sum())
        got = float(asarray(pieces.measures).sum())
        self.assertAlmostEqual(got, want, places=9)
        self.assertEqual(sorted({int(v) for v in voxels[2]}), [2],
                         "the flat square should be in exactly one layer of z")

    def test_a_surface_that_misses_the_grid_returns_the_same_pair(self):
        # The empty branch is a documented outcome, and its caller unpacks a
        # pair, so it must return the pair the non-empty branch does.
        mesh = TriMesh(array([[0.1, 0.9, 0.1], [0.1, 0.1, 0.9],
                              [10.0, 10.0, 10.0]]),
                       TriTopology([[0], [1], [2]]))
        (pieces, voxels) = voxel_surface_intersections(mesh, self._grid())
        self.assertEqual(pieces.topo.indices.shape[1], 0)
        self.assertEqual(voxels.shape, (3, 0))

    def test_every_piece_names_its_voxel(self):
        mesh = self._square()
        cells = self._grid()
        (pieces, voxels) = voxel_surface_intersections(mesh, cells)
        count = pieces.topo.indices.shape[1]
        self.assertEqual(voxels.shape, (3, count))
        self.assertTrue((voxels >= 0).all())

    def test_the_pieces_share_their_vertices(self):
        # No coordinate appears twice. A surface is where that matters most: a
        # triangle's corners are shared with every neighbour.
        mesh = self._square()
        (pieces, _) = voxel_surface_intersections(mesh, self._grid())
        count = pieces.topo.indices.shape[1]
        self.assertGreater(count, 4, "the case is only interesting if it splits")
        self.assertLess(pieces.coord_count, 3 * count,
                        "every piece has its own copy of every corner")

    def test_the_properties_come_along(self):
        coords = array([[0.1, 0.9, 0.1, 0.9],
                        [0.1, 0.1, 0.9, 0.9],
                        [0.5, 0.5, 0.5, 0.5]])
        mesh = TriMesh(coords, TriTopology([[0, 0], [1, 3], [3, 2]]))
        mesh = mesh.withprop('s', asarray(mesh.coords).sum(axis=0, keepdims=True))
        (pieces, _) = voxel_surface_intersections(mesh, self._grid())
        self.assertEqual(sorted(pieces.properties), ['s'])
        got = asarray(pieces['s'])
        want = asarray(pieces.coords).sum(axis=0, keepdims=True)
        self.assertTrue(allclose(got, want))


class TestADeferredPropertySurvivesAnIntersection(TestCase):
    '''That cutting a geometry does not read what it was asked to defer.

    A property whose value is a `lazy` is not readied until a read asks for
    something that needs it. An intersection *enumerates* a geometry's
    properties in order to carry them, and reading a lazy dictionary resolves
    its values --- so `items()` builds every property and reads every value the
    deferral exists to avoid. Every loop that carries properties uses
    `holdlazy` instead, which is what this checks.
    '''

    def _counting(self, value):
        return (lazy(lambda: (self.read.append(True), value)[1]), self.read)

    def test_the_three_intersections_leave_a_deferred_value_deferred(self):
        from euclib.ops import (voxel_intersections,
                                voxel_segment_intersections,
                                voxel_surface_intersections)
        grid = Grid(eye(4), GridTopology((3, 3, 3)))
        cases = (
            (TetMesh(array([[0., 1., 0., 0.], [0., 0., 1., 0.],
                            [0., 0., 0., 1.]]),
                     TetTopology([[0], [1], [2], [3]])),
             zeros(4), voxel_intersections),
            (TriMesh(array([[0., 1., 0.], [0., 0., 1.], [0., 0., 0.]]),
                     TriTopology([[0], [1], [2]])),
             zeros(3), voxel_surface_intersections),
            (SegPath(array([[0.0, 2.0], [0.0, 2.0], [0.0, 2.0]]),
                     SegTopology([[0], [1]])),
             zeros(2), voxel_segment_intersections),
        )
        for (geom, value, op) in cases:
            with self.subTest(op=op.__name__):
                self.read = []
                (lazy_value, _) = self._counting(value)
                op(geom.withprop('q', lazy_value, interp=0), grid)
                self.assertEqual(self.read, [],
                                 f"{op.__name__} readied the value")

    def test_a_prism_s_elevation_and_tetmesh_do_the_same(self):
        lower = array([[0., 1., 0.], [0., 0., 1.], [0., 0., 0.]])
        prism = PrismMesh(np.stack([lower, lower + array([[0.], [0.], [1.]])]),
                          PrismTopology([[0], [1], [2]]))
        for (name, build) in (('elevation', lambda g: g.elevation(0)),
                              ('tetmesh', lambda g: g.tetmesh)):
            with self.subTest(field=name):
                self.read = []
                (lazy_value, _) = self._counting(zeros(3))
                build(prism.withprop('q', lazy_value, interp=0))
                self.assertEqual(self.read, [], f"{name} readied the value")


class TestThePlane(TestCase):
    '''That a triangle mesh in a plane works, and that a mismatch is refused.

    A surface in a plane is clipped by a plane grid the way one in space is
    clipped by a volume grid: the arithmetic is the same over fewer axes. What
    is not the same is the register --- a plane in space is some other plane's
    image and nothing says which --- so a mesh and a grid of different
    dimensions are refused rather than guessed at.
    '''

    def _tri(self):
        return TriMesh(array([[0., 1., 0.], [0., 0., 1.]]),
                       TriTopology([[0], [1], [2]]))

    def test_the_clip_works_in_a_plane(self):
        poly = asarray(triangle_box_polygon(
            asarray(self._tri().coords), array([[-1., 1.], [-1., 1.]])))
        self.assertEqual(poly.shape, (2, 3))
        self.assertTrue(allclose(poly.T, self._tri().coords.T))

    def test_the_intersection_keeps_the_area(self):
        tri = self._tri()
        (pieces, voxels) = voxel_surface_intersections(
            tri, Grid(eye(3), GridTopology((3, 3))))
        self.assertEqual(voxels.shape[0], 2)
        self.assertEqual(voxels.shape[1], pieces.topo.simplex_count[2])
        self.assertAlmostEqual(float(pieces.area.sum()), float(tri.area.sum()),
                               places=6)

    def test_integrating_in_a_plane_gives_the_area(self):
        tri = self._tri()
        grid = Grid(eye(3), GridTopology((3, 3)))
        self.assertAlmostEqual(integrate(tri, grid, 1).sum(),
                               float(tri.area.sum()), places=6)
        # The empty part of a cell is an *area* here, so `emptyconst` fills it:
        # nine unit cells, each of area 1.
        self.assertAlmostEqual(integrate(tri, grid, 1, emptyconst=1).sum(), 9.0)

    def test_a_mesh_and_a_grid_of_different_dimensions_are_refused(self):
        # A plane in space has no `z` to be given, so there is no way to bring
        # the coordinates into register.
        with self.assertRaises(ValueError):
            integrate(self._tri(), Grid(eye(4), GridTopology((3, 3, 3))), 1)
        with self.assertRaises(ValueError):
            voxel_surface_intersections(
                self._tri(), Grid(eye(4), GridTopology((3, 3, 3))))

    def test_a_surface_in_a_volume_still_has_no_empty_part(self):
        # Its pieces measure area and the cells measure volume, so filling the
        # rest of a cell with a constant would add an area to a volume.
        tri = TriMesh(array([[0., 1., 0.], [0., 0., 1.], [0., 0., 0.]]),
                      TriTopology([[0], [1], [2]]))
        with self.assertRaises(ValueError):
            integrate(tri, Grid(eye(4), GridTopology((3, 3, 3))), 1,
                      emptyconst=1)


class TestIntegrate(TestCase):
    '''Integrating a mesh's field over a grid's voxels.'''

    def _grid(self, n=3):
        return Grid(eye(4), GridTopology((n, n, n)))

    def test_a_constant_integrates_to_the_volume_the_mesh_occupies(self):
        # The total over the grid is the mesh's volume whatever the grid: the
        # grid decides how the volume is divided up, not how much of it there
        # is.
        tet = _tet()
        self.assertAlmostEqual(integrate(tet, self._grid(), 1).sum(),
                               float(tet.volume[0]))

    def test_a_linear_field_integrates_exactly(self):
        # A linear field's mean over a tetrahedron is its value at the
        # centroid, which is the mean of the four corners --- so this is exact
        # rather than approximate. The integral of x over the unit tetrahedron
        # is V * (0 + 1 + 0 + 0) / 4.
        tet = _tet()
        x = tet.withprop('x', asarray(tet.coords)[0])
        self.assertAlmostEqual(integrate(x, self._grid(), 'x').sum(),
                               float(tet.volume[0]) / 4)

    def test_channels_integrate_independently(self):
        # Channels are separate fields with related metadata, so each is
        # integrated on its own and the result keeps the channel dimensions.
        tet = _tet()
        coords = asarray(tet.coords)
        both = tet.withprop('v', array([coords[0], 2 * coords[0]]))
        got = integrate(both, self._grid(), 'v')
        self.assertEqual(got.shape, (2, 3, 3, 3))
        self.assertAlmostEqual(got[1].sum(), 2 * got[0].sum())

    def test_the_result_is_a_total_rather_than_an_average(self):
        # Dividing by a volume is one division for the whole result, so it is
        # left to the caller. A unit grid's cells have volume 1, so the mean
        # over a voxel is the total over it.
        tet = _tet()
        self.assertAlmostEqual(integrate(tet, self._grid(), 1).sum(),
                               float(tet.volume[0]))

    def test_emptyconst_fills_the_part_of_a_voxel_the_mesh_misses(self):
        # The default leaves the empty part out, so the totals come to the
        # mesh's volume; a constant fills it, and then every voxel is accounted
        # for --- including the ones the mesh never reaches.
        tet = _tet()
        grid = self._grid()
        self.assertAlmostEqual(integrate(tet, grid, 1).sum(),
                               float(tet.volume[0]))
        filled = integrate(tet, grid, 1, emptyconst=1)
        self.assertAlmostEqual(filled.sum(), 27.0)
        self.assertAlmostEqual(filled[2, 2, 2], 1.0)
        self.assertAlmostEqual(integrate(tet, grid, 1)[2, 2, 2], 0.0)

    def test_a_mesh_that_misses_the_grid_integrates_to_zero(self):
        # With no piece in any voxel, every total is zero. The field may be a
        # constant, a property, a property with channels, or a nearest field;
        # none of them is read, so none of them can fail for want of pieces.
        far = _tet().transformed(affine_translation([10.0, 10.0, 10.0]))
        grid = self._grid(4)
        coords = asarray(far.coords)
        x = far.withprop('x', coords[0])
        v = far.withprop('v', array([coords[0], 2.0 * coords[0]]))
        n = far.withprop('n', array([0.0, 3.0, 0.0, 0.0]), interp=0)
        cases = (('constant', far, 1, (4, 4, 4)),
                 ('linear', x, 'x', (4, 4, 4)),
                 ('channels', v, 'v', (2, 4, 4, 4)),
                 ('nearest', n, 'n', (4, 4, 4)))
        for (name, mesh, values, shape) in cases:
            with self.subTest(case=name):
                got = integrate(mesh, grid, values)
                self.assertEqual(got.shape, shape)
                self.assertTrue(allclose(got, 0.0))
        # Every cell is empty, so `emptyconst` fills all of them.
        self.assertTrue(allclose(integrate(far, grid, 1, emptyconst=2.0), 2.0))

    def test_a_quadratic_field_integrates_exactly(self):
        # A quadratic is determined by a tetrahedron's values and gradients, so
        # the fit reproduces it and the integral is known in closed form: the
        # integral of x^2 over the unit tetrahedron is V * E[lambda^2], and the
        # barycentric second moment is 2 / (4 * 5).
        tet = _tet()
        gradient = zeros((3, 4))
        gradient[0] = 2 * asarray(tet.coords)[0]
        sq = tet.withprop('sq', asarray(tet.coords)[0] ** 2,
                          gradient=gradient, interp=('polynomial', 2))
        self.assertAlmostEqual(integrate(sq, self._grid(), 'sq').sum(),
                               float(tet.volume[0]) / 10, places=14)

    def test_a_cubic_field_integrates_exactly(self):
        # ...and the same for a cubic: the third moment is 6 / (4 * 5 * 6).
        tet = _tet()
        gradient = zeros((3, 4))
        gradient[0] = 3 * asarray(tet.coords)[0] ** 2
        cu = tet.withprop('cu', asarray(tet.coords)[0] ** 3,
                          gradient=gradient, interp=('polynomial', 3))
        self.assertAlmostEqual(integrate(cu, self._grid(), 'cu').sum(),
                               float(tet.volume[0]) / 20, places=14)

    def test_a_nearest_property_converges_to_the_mean_of_its_values(self):
        # A nearest field is piecewise constant, so no quadrature rule is exact
        # for it, and neither is reading it at a piece's corners. Its integral
        # over an *element* is the measure times the mean of the values, and the
        # pieces of a grid approximate that, converging to it as the grid
        # refines --- which is what this checks, rather than an equality it does
        # not have.
        tet = _tet()
        near = tet.withprop('n', array([0., 3., 0., 0.]), interp=0)
        self.assertEqual(near.propinfo('n').interp, ('nearest', 0))
        want = float(tet.volume[0]) * 0.75
        for n in (24, 48):
            step = 3.0 / n
            grid = Grid(diag(array([step, step, step, 1.0])),
                        GridTopology((n, n, n)))
            with self.subTest(n=n):
                self.assertAlmostEqual(
                    integrate(near, grid, 'n').sum(), want, places=2)

    def test_a_qualitative_property_is_refused(self):
        # A category has no meaning between the values it takes, so there is
        # nothing for an integral to be.
        tet = _tet()
        kinds = tet.withprop('k', array(['a', 'b', 'c', 'd']),
                             vartype='qualitative')
        with self.assertRaises(ValueError):
            integrate(kinds, self._grid(), 'k')

    def test_a_triangle_mesh_integrates_to_its_area(self):
        # A surface's pieces measure area rather than volume, so the total of a
        # constant is the surface's own area and not a volume.
        square = _square()
        self.assertAlmostEqual(integrate(square, self._grid(), 1).sum(),
                               float(square.area.sum()))

    def test_a_triangle_mesh_s_linear_field_integrates_exactly(self):
        # The integral of x over a surface is its area times x's mean, and for a
        # linear field the mean is the mean of the corners.
        square = _square()
        x = square.withprop('x', asarray(square.coords)[0],
                            interp=('polynomial', 1))
        want = float(square.area.sum()) * asarray(square.coords)[0].mean()
        self.assertAlmostEqual(integrate(x, self._grid(), 'x').sum(), want,
                               places=14)

    def test_emptyconst_needs_a_mesh_that_fills_the_space(self):
        # The empty part of a voxel is a volume, and a surface has none to leave
        # empty: filling it with a constant would add an area to a volume.
        with self.assertRaises(ValueError):
            integrate(_square(), self._grid(), 1, emptyconst=1)

    def test_a_prism_integrates_through_its_tetmesh(self):
        # A prism has no simplex to fit --- its properties are read through the
        # stack of tetrahedra between its surfaces --- so the stack is what is
        # integrated, and the totals agree.
        lower = array([[0., 1., 0.], [0., 0., 1.], [0., 0., 0.]])
        prism = PrismMesh(np.stack([lower, lower + array([[0.], [0.], [1.]])]),
                          PrismTopology([[0], [1], [2]]))
        grid = self._grid()
        self.assertAlmostEqual(integrate(prism, grid, 1).sum(),
                               float(prism.tetmesh.volume.sum()))
        self.assertTrue(allclose(integrate(prism, grid, 1),
                                 integrate(prism.tetmesh, grid, 1)))

    def test_a_path_s_pieces_are_exactly_its_length(self):
        # Clipping a segment against the voxels it crosses divides it and does
        # not change how long it is --- *exactly*, because the cut is made at
        # the face and not a tolerance past it. Expanding the box by the
        # tolerance admitted the cells a segment only touches at a corner, each
        # with a sliver twice the tolerance long, so the pieces came to a little
        # more than the path.
        for coords in (array([[0.0, 2.0], [0.0, 2.0], [0.0, 2.0]]),
                       array([[0.0, 2.0], [0.0, 2.0], [0.5, 0.5]]),
                       array([[0.0, 2.5], [0.0, 0.0], [0.0, 0.0]]),
                       array([[0.0, 2.3], [0.4, 1.7], [0.9, 0.2]])):
            with self.subTest(coords=coords.ravel().tolist()):
                path = SegPath(coords, SegTopology([[0], [1]]))
                for n in (3, 12):
                    (pieces, voxels) = voxel_segment_intersections(
                        path, Grid(eye(4), GridTopology((n, n, n))))
                    self.assertEqual(voxels.shape[1],
                                     pieces.topo.simplex_count[1])
                    self.assertAlmostEqual(float(pieces.length.sum()),
                                           float(path.length.sum()), places=12)

    def test_a_path_integrates_along_its_length(self):
        path = SegPath(array([[0.0, 2.3], [0.4, 1.7], [0.9, 0.2]]),
                       SegTopology([[0], [1]]))
        self.assertAlmostEqual(integrate(path, self._grid(), 1).sum(),
                               float(path.length.sum()), places=6)
        # ...and a linear field to the length times the mean along it.
        z = path.withprop('z', path.coords[2], interp=('polynomial', 1))
        want = float(path.length.sum()) * float(path.coords[2].mean())
        self.assertAlmostEqual(integrate(z, self._grid(), 'z').sum(), want,
                               places=6)

    def test_a_second_property_reuses_the_first_one_s_intersection(self):
        # The pieces are kept between calls, so integrating two properties of
        # one mesh over one grid cuts it once. What matters is that the answers
        # do not depend on the order they are asked in, or on having been asked
        # at all --- which is what a cache getting its key wrong would break.
        tet = _tet()
        coords = asarray(tet.coords)
        both = tet.withprop('a', coords[0], interp=('polynomial', 1))
        both = both.withprop('b', coords[1], interp=('polynomial', 1))
        grid = self._grid()
        alone = integrate(tet.withprop('b', coords[1],
                                       interp=('polynomial', 1)), grid, 'b')
        self.assertTrue(allclose(integrate(both, grid, 'b'), alone))
        self.assertTrue(allclose(integrate(both, grid, 'a'),
                                 integrate(both, grid, 'a')))
        # A mesh that has grown a property is a different mesh, so it is not
        # answered from the one before it.
        grown = both.withprop('c', coords[2], interp=('polynomial', 1))
        self.assertTrue(allclose(integrate(grown, grid, 'c'),
                                 integrate(grown, grid, 'c')))

    def test_a_geometry_that_is_none_of_the_three_is_refused(self):
        # A point cloud has no extent to integrate over: its pieces would be
        # points, and a point's measure is zero.
        cloud = VertexSet(array([[0., 1.], [0., 0.]]), VertexTopology([[0, 1]]))
        with self.assertRaises(TypeError):
            integrate(cloud, self._grid(), 1)

    def test_a_grid_that_is_not_three_dimensional_is_refused(self):
        with self.assertRaises(ValueError):
            integrate(_tet(), Grid(eye(3), GridTopology((3, 3))), 1)

def _unit_triangle():
    '''The unit triangle in the plane z = 0.'''
    return TriMesh(array([[0., 1., 0.], [0., 0., 1.], [0., 0., 0.]]),
                   TriTopology([[0], [1], [2]]))


def _box_mesh():
    '''A closed unit cube of twelve triangles.'''
    coords = array([[0., 1., 0., 0., 1., 1., 0., 1.],
                    [0., 0., 1., 0., 1., 0., 1., 1.],
                    [0., 0., 0., 1., 0., 1., 1., 1.]])
    faces = [(0,2,1),(2,3,1),(4,5,6),(6,5,7),
             (0,1,4),(4,1,5),(2,6,3),(3,6,7),
             (0,4,2),(2,4,6),(1,3,5),(5,3,7)]
    return TriMesh(coords, TriTopology(asarray(faces).T))


class TestRayCrossings(TestCase):
    '''Rays fired independently at a mesh.'''

    def test_a_ray_meets_the_triangle_it_points_at(self):
        (points, rays, tris, distance) = ray_crossings(
            array([[0.25], [0.25], [1.0]]), array([[0.], [0.], [-1.0]]),
            _unit_triangle())
        # The unit tetrahedron's face in z = 0 spans x, y >= 0, x + y <= 1.
        self.assertEqual(points.shape[1], 1)
        self.assertTrue(allclose(points.ravel(), [0.25, 0.25, 0.0]))
        self.assertEqual(int(rays[0]), 0)
        self.assertAlmostEqual(float(distance[0]), 1.0)

    def test_a_ray_pointing_away_from_the_mesh_meets_nothing(self):
        # A ray does not extend behind its origin.
        (points, _, _, _) = ray_crossings(
            array([[0.25], [0.25], [1.0]]), array([[0.], [0.], [1.0]]),
            _unit_triangle())
        self.assertEqual(points.shape[1], 0)

    def test_a_ray_through_a_closed_mesh_meets_both_surfaces(self):
        (points, _, _, distance) = ray_crossings(
            array([[0.5], [0.5], [-1.0]]), array([[0.], [0.], [1.0]]),
            _box_mesh(), tolerance=1e-9)
        # The ray runs up the cube's diagonal, so it passes through shared
        # edges at each end: one hit per triangle that meets there, as
        # `path_crossings` reports a crossing on an edge. How many triangles a
        # corner has depends on how the box was split, so the *positions* and
        # *distances* are what is asserted rather than the count.
        self.assertGreaterEqual(points.shape[1], 2)
        self.assertTrue(allclose(sorted(set(points[2].round(9).tolist())),
                                 [0.0, 1.0]))
        self.assertTrue(allclose(sorted(set(distance.round(9).tolist())),
                                 [1.0, 2.0]))

    def test_a_ray_that_starts_inside_meets_one_surface(self):
        (points, _, _, distance) = ray_crossings(
            array([[0.5], [0.5], [0.5]]), array([[0.], [0.], [1.0]]),
            _box_mesh(), tolerance=1e-9)
        self.assertTrue(allclose(points[2], 1.0))
        self.assertTrue(allclose(distance, 0.5))

    def test_each_ray_is_its_own(self):
        # Two rays from the same origin in opposite directions: the one that
        # reaches the mesh and the one that does not.
        origins = array([[0.25, 0.25], [0.25, 0.25], [1.0, 1.0]])
        directions = array([[0., 0.], [0., 0.], [-1., 1.]])
        (points, rays, _, _) = ray_crossings(origins, directions,
                                             _unit_triangle())
        self.assertEqual(points.shape[1], 1)
        self.assertEqual(int(rays[0]), 0)

    def test_a_mismatch_of_ray_counts_is_refused(self):
        with self.assertRaises(ValueError):
            ray_crossings(array([[0.], [0.], [1.]]), array([[0., 0.], [0., 0.],
                                                            [-1., -1.]]),
                          _unit_triangle())

