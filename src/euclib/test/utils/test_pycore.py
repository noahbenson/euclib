# -*- coding: utf-8 -*-
###############################################################################
# euclib/test/utils/test_pycore.py
#
# AI-ASSISTANCE NOTICE
# This file was written with AI assistance and has not yet been carefully
# reviewed by a human. Verify behaviour against the tests.
'''Tests for the ``euclib.utils._pycore`` module.'''

# Dependencies ###############################################################

from __future__ import annotations

from unittest import TestCase, skipUnless

import numpy as np
from numpy import (allclose, array, arange, array_equal, asarray,
                   cross, dot, ones, stack, zeros, float64, int64)

import immlib.math as im

from euclib.utils import (closest_simplex, face_weights,
                          tetrahedron_box_intersection, simplex_measures,
                          triangle_box_polygon, unique_columns)
from numpy.random import default_rng

from immlib.util._numeric import torch as _torch
from euclib.utils import _pycore as python_kernel
from euclib.utils._core import using_c_extension


def mag(one, /):
    '''The magnitude, whether the argument is a quantity or an array.'''
    return asarray(one.m) if hasattr(one, 'm') else asarray(one)


# Tests ######################################################################

class TestUniqueColumns(TestCase):
    '''Tests for the ``unique_columns`` kernel.'''

    def test_deduplicates_and_sorts(self):
        mat = array([[0, 1, 0],
                     [1, 2, 2]])
        res = unique_columns(mat)
        self.assertEqual(res.tolist(), [[0, 0, 1],
                                        [1, 2, 2]])

    def test_is_canonical_under_column_order(self):
        # The same set of columns, presented in a different order.
        a = array([[0, 1, 0], [1, 2, 2]])
        b = array([[1, 0, 0], [2, 1, 2]])
        self.assertEqual(unique_columns(a).tolist(), [[0, 0, 1],
                                                      [1, 2, 2]])
        self.assertEqual(unique_columns(a).tolist(),
                         unique_columns(b).tolist())

    def test_is_canonical_under_row_order(self):
        # A column whose entries are permuted is the same simplex.
        a = array([[0, 1], [1, 2], [2, 0]])
        b = array([[2, 1], [0, 2], [1, 0]])
        self.assertEqual(unique_columns(a).tolist(),
                         unique_columns(b).tolist())

    def test_deduplicates_simplices(self):
        # A point cloud is its own simplex collection.
        points = array([[0], [1], [2]])
        self.assertEqual(unique_columns(points).tolist(), [[0], [1], [2]])
        # Two distinct triangles are both kept.
        tris = array([[0, 0], [1, 2], [2, 3]])
        self.assertEqual(unique_columns(tris).tolist(), [[0, 0],
                                                         [1, 2],
                                                         [2, 3]])
        # The same triangle expressed in two vertex orders deduplicates to one.
        tris = array([[0, 0], [1, 2], [2, 1]])
        self.assertEqual(unique_columns(tris).tolist(), [[0],
                                                         [1],
                                                         [2]])

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            unique_columns(array([1, 2, 3]))


class TestSimplexMeasures(TestCase):
    '''Tests for the ``simplex_measures`` kernel.

    A simplex's measure is its extent: a length, an area, or a volume. Unlike
    the searches that share this module --- ``nearest_vertices`` and
    ``closest_simplex``, which choose and therefore have nothing to
    differentiate --- a measure *is* a continuous function of the coordinates,
    and its docstring promises the coordinates' backend. So a tensor's gradient
    has to reach the coordinates through it, which is what these check.

    The function must therefore keep the coordinates' backend. A small negative
    gram determinant clamped with ``torch.clamp`` has no dispatch for the
    quantity immlib's arithmetic produces, so a tensor has to be handed to the
    function to see that the backend survives.
    '''

    def _torch(self):
        if not _torch.is_installed():                        # pragma: no cover
            self.skipTest("torch is not installed")
        return _torch

    #: A unit segment, a unit right triangle, and the standard tetrahedron.
    SEGMENT = array([[0., 3.], [0., 0.]])
    TRIANGLE = array([[0., 1., 0.], [0., 0., 1.], [0., 0., 0.]])
    TETRAHEDRON = array([[0., 1., 0., 0.], [0., 0., 1., 0.],
                         [0., 0., 0., 1.]])

    def test_it_measures_each_order(self):
        self.assertTrue(allclose(
            simplex_measures(self.SEGMENT, array([[0], [1]])), [3.0]))
        self.assertTrue(allclose(
            simplex_measures(self.TRIANGLE, array([[0], [1], [2]])), [0.5]))
        self.assertTrue(allclose(
            simplex_measures(self.TETRAHEDRON, array([[0], [1], [2], [3]])),
            [1.0 / 6.0]))

    def test_a_tensor_geometry_carries_its_gradient(self):
        '''Against a central difference of the array path, entry by entry.

        Checking that a gradient merely *exists* would pass for one that was
        wrong; the difference is what says it is the right one.
        '''
        torch = self._torch()
        coords = torch.tensor(self.TRIANGLE, dtype=torch.float64,
                              requires_grad=True)
        indices = array([[0], [1], [2]])
        got = simplex_measures(coords, indices)
        self.assertTrue(getattr(got, 'requires_grad', False),
                        "the measures of a tensor must carry a gradient")
        got.sum().backward()

        want = zeros(self.TRIANGLE.shape)
        step = 1e-6
        for i in range(self.TRIANGLE.shape[0]):
            for j in range(self.TRIANGLE.shape[1]):
                up = zeros(self.TRIANGLE.shape)
                down = zeros(self.TRIANGLE.shape)
                up[i, j], down[i, j] = step, -step
                want[i, j] = (
                    sum(simplex_measures(self.TRIANGLE + up, indices))
                    - sum(simplex_measures(self.TRIANGLE + down, indices))
                ) / (2 * step)
        self.assertLess(abs(coords.grad.numpy() - want).max(), 1e-6)

    def test_the_two_backends_agree(self):
        torch = self._torch()
        for (label, coords, indices) in (
                ('a segment', self.SEGMENT, array([[0], [1]])),
                ('a triangle', self.TRIANGLE, array([[0], [1], [2]])),
                ('a tetrahedron', self.TETRAHEDRON,
                 array([[0], [1], [2], [3]]))):
            with self.subTest(shape=label):
                want = simplex_measures(coords, indices)
                got = simplex_measures(
                    torch.tensor(coords, dtype=torch.float64), indices)
                # Asserted as *equal*, not as less than a tolerance: two
                # implementations doing the same arithmetic should agree to the
                # last bit, and `assertLess(x, 0.0)` cannot say so.
                self.assertEqual(
                    float(abs(asarray(mag(got)) - asarray(mag(want))).max()), 0.0)

    def test_the_units_of_the_coordinates_survive(self):
        '''A bare zero does not align with a determinant's units.

        The clamp writes its zero as ``0.0 * x`` for this reason, and a first
        version that wrote ``0.0`` broke exactly this.
        '''
        import pint
        ureg = pint.UnitRegistry()
        coords = self.TRIANGLE * ureg.meter
        got = simplex_measures(coords, array([[0], [1], [2]]))
        self.assertEqual(str(got.units), 'meter ** 2')

    def test_a_vertex_measure_is_zero(self):
        # A 0-simplex is one corner: three of them measure nothing.
        self.assertTrue(allclose(
            simplex_measures(self.TRIANGLE, array([[0, 1, 2]])),
            [0.0, 0.0, 0.0]))

    def test_a_vertex_measure_keeps_the_backend(self):
        # The zero of a point is still a measure, so it belongs to the
        # coordinates' array rather than becoming a NumPy one.
        torch = self._torch()
        coords = torch.tensor(self.TRIANGLE, dtype=torch.float64)
        got = simplex_measures(coords, array([[0, 1, 2]]))
        self.assertTrue(torch.is_tensor(getattr(got, 'm', got)),
                        f"a tensor geometry's vertex measures came back "
                        f"{type(got)}")
        self.assertEqual(asarray(mag(got)).shape, (3,))
        self.assertTrue(allclose(mag(got), zeros(3)))

    def test_a_vertex_measure_keeps_the_units(self):
        import pint
        ureg = pint.UnitRegistry()
        got = simplex_measures(self.TRIANGLE * ureg.meter, array([[0, 1, 2]]))
        self.assertTrue(allclose(mag(got), zeros(3)))
        self.assertEqual(str(got.units), 'meter')


class TestFaceWeights(TestCase):
    '''The weights of the nearest point on each simplex, to its position.

    `face_weights` is handed its corners as ``(D, K+1, Q)`` --- one simplex per
    position, the search having already chosen which. The third axis is the
    query axis, not a face axis: treating it as a face axis gives weights of
    ``(K-1, Q, Q)`` and a result quadratic in the *positions*, which no mesh is
    small enough to afford.

    Nothing needed the axis. These are the two things that say so: the shape of
    what the projection returns, which is the cheap and direct check, and an
    agreement with the old construction written out below, which is the check
    that a different *answer* was not traded for the smaller one.
    '''

    def _corners_and_query(self, dim, k, count, /, rng):
        coords = rng.normal(size=(dim, 40))
        topo = array([rng.choice(40, size=k, replace=False)
                      for _ in range(12)]).T
        query = rng.normal(size=(dim, count))
        (index, _) = closest_simplex(coords, topo, query, None)
        return (coords[:, topo[:, index]], query)

    def test_the_projection_is_one_simplex_per_position(self):
        '''The intermediate is ``(S, Q)``, not ``(S, Q, Q)``.'''
        from euclib.utils._pycore import _face_projection
        rng = np.random.default_rng(51)
        for (dim, k, count) in ((2, 3, 7), (3, 4, 5), (2, 2, 9), (3, 2, 6)):
            (corners, query) = self._corners_and_query(dim, k, count, rng)
            # Every sub-face, so the widest case: all of the corners at once.
            # A k-row topology is a simplex with k corners.
            for size in range(1, k + 1):
                members = list(range(k))[:size]
                (weight, inside, d2) = _face_projection(
                    corners[:, members], query)
                with self.subTest(dim=dim, corners=k, subface=size):
                    self.assertEqual(tuple(np.asarray(weight).shape),
                                     (len(members), count),
                                     "the projection has an axis per position"
                                     " *and* one per face")
                    self.assertEqual(tuple(np.asarray(inside).shape), (count,))
                    self.assertEqual(tuple(np.asarray(d2).shape), (count,))

    def test_it_gives_the_weights_the_old_construction_gave(self):
        rng = np.random.default_rng(52)
        for (dim, k) in ((2, 3), (3, 4), (2, 2), (3, 3)):
            (corners, query) = self._corners_and_query(dim, k, 20, rng)
            want = self._one_face_at_a_time(corners, query)
            got = np.asarray(face_weights(corners, query))
            with self.subTest(dim=dim, corners=k):
                self.assertEqual(got.shape, want.shape)
                self.assertLess(np.abs(got - want).max(), 1e-12)

    def _one_face_at_a_time(self, corners, query, /):
        '''`face_weights` as it was, with the face axis and the diagonal.'''
        from numpy import full, inf, where
        from itertools import combinations
        (d, k1, m) = corners.shape
        q = query.shape[1]
        best_d2 = full((m, q), inf)
        best_w = zeros((k1 - 1, m, q))
        for size in range(1, k1 + 1):
            for members in combinations(range(k1), size):
                (weight, inside, d2) = self._old_projection(
                    corners[:, list(members)], query)
                better = np.asarray(inside) & (np.asarray(d2) < best_d2)
                if not better.any():
                    continue
                pieces = [zeros((m, q)) for _ in range(k1 - 1)]
                for (j, corner) in enumerate(members):
                    if corner < k1 - 1:
                        pieces[corner] = weight[j]
                candidate = np.asarray(im.mag(im.stack(pieces)))
                best_d2 = where(better, np.asarray(d2), best_d2)
                best_w = im.where(better[None, :, :], candidate, best_w)
        cols = arange(q)
        return np.asarray(im.mag(best_w))[:, cols, cols]

    def _old_projection(self, corners, query, /):
        from euclib.utils._pycore import _TOLERANCE
        (d, s, m) = corners.shape
        q = query.shape[1]
        origin = corners[:, 0].T[:, :, None]
        if s == 1:
            weight = im.quant(corners).new_ones((1, m, q))
        else:
            edges = im.subtract(im.permute(corners[:, 1:], (2, 0, 1)), origin)
            rel = im.subtract(im.permute(query.T[None, :, :], (0, 2, 1)), origin)
            et = im.permute(edges, (0, 2, 1))
            rest = im.matmul(im.pinv(im.matmul(et, edges)),
                             im.matmul(et, rel))
            last = im.subtract(1.0, im.sum(rest, axis=1))
            weight = im.concatenate([last[None, :, :],
                                     im.permute(rest, (1, 0, 2))], axis=0)
        near = im.sum(im.multiply(corners[:, :, :, None],
                                  weight[None, :, :, :]), axis=1)
        diff = im.subtract(query[:, None, :], near)
        d2 = im.sum(im.multiply(diff, diff), axis=0)
        inside = im.mag(im.all(im.greater_equal(weight, -_TOLERANCE), axis=0))
        return (weight, inside, d2)


class TestTriangleBoxPolygon(TestCase):
    '''Tests for the ``triangle_box_polygon`` kernel.'''

    def test_a_triangle_outside_a_box_gives_an_empty_polygon_of_the_right_shape(self):
        poly = triangle_box_polygon(
            array([[0., 1., 2.], [0., 1., 2.]]),
            array([[10., 11.], [10., 11.]]))
        self.assertEqual(poly.shape, (2, 0))


class TestFaceIsFlat(TestCase):
    '''Whether a set of corners spans an area, rather than a line or a point.'''

    def test_collinear_corners_do_not_span_an_area(self):
        # The predicate reads the corners in the plane's own frame. A line
        # along an axis and a line along a diagonal must both project to a
        # line; comparing the raw three-dimensional components cannot say so.
        for (label, corners, normal) in (
                ('along an axis',
                 [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)],
                 array([0.0, 0.0, 1.0])),
                ('along a diagonal',
                 [(0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (2.0, 2.0, 2.0)],
                 array([1.0, -1.0, 0.0]))):
            with self.subTest(line=label):
                self.assertFalse(python_kernel._face_is_flat(corners, normal))

    def test_three_corners_off_a_line_span_an_area(self):
        corners = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
        self.assertTrue(
            python_kernel._face_is_flat(corners, array([0.0, 0.0, 1.0])))


class TestTheTwoKernelsAgree(TestCase):
    '''That the C kernel and the pure-Python one answer alike on flat input.

    The C extension is the accelerated counterpart of the Python kernels, which
    are the definition of correct behaviour and the thing it is tested for
    parity against. Given an *exactly* flat tetrahedron --- two coincident
    corners, volume zero --- both kernels must report that it encloses no
    region.

    The pair below comes from the left hemisphere of the example subject, where
    the white and pial surfaces touch and flat tetrahedra are common. The
    coordinates carry the precision of the FreeSurfer surfaces they came from.
    A mesh built from real cortical surfaces contains many such tetrahedra, and
    no synthetic mesh has one.
    '''

    #: A tetrahedron whose first and last corners are the same point, and the
    #: voxel containing it. The coordinates carry the precision of the FreeSurfer
    #: surfaces they came from.
    FLAT = array([[39.74984359741211, 43.49410629272461, 44.60102844238281,
                   39.74984359741211],
                  [68.12594223022461, 67.59426879882812, 71.98847961425781,
                   68.12594223022461],
                  [41.90864950418472, 42.252100706100464, 42.600938975811005,
                   41.90864950418472]])
    BOX = array([[44.5, 45.5], [69.5, 70.5], [41.5, 42.5]])

    def test_the_tetrahedron_really_is_flat(self):
        # If this drifts, the rest of the class is testing nothing.
        (a, b, c, d) = (self.FLAT[:, 0], self.FLAT[:, 1], self.FLAT[:, 2],
                        self.FLAT[:, 3])
        self.assertTrue(array_equal(a, d), "the first and last corners differ")
        volume = abs(float(dot(cross(b - a, c - a), d - a))) / 6.0
        self.assertEqual(volume, 0.0)

    #: The C and Python kernels must agree that a flat tetrahedron has no
    #: region. The guard has to skip the region's *corners* and its *filling*
    #: together: zeroing only the corner count leaves the flow reaching the
    #: filling, which then runs on normals that were never computed.

    def test_the_two_kernels_agree_on_it(self):
        # The dispatched kernel is the C one wherever the extension is loaded.
        # Where it is absent there is nothing to compare, and the case is skipped
        # rather than passing for the wrong reason.
        if not using_c_extension:
            self.skipTest("the C extension is not loaded")
        (_, native) = python_kernel.tetrahedron_box_intersection(
            self.FLAT, self.BOX, 1.814e-07)
        (_, dispatched) = tetrahedron_box_intersection(
            self.FLAT, self.BOX, 1.814e-07)
        self.assertEqual(
            dispatched.shape[1], native.shape[1],
            f"the C kernel returned {dispatched.shape[1]} tetrahedra where the"
            f" pure-Python one returned {native.shape[1]}")

    def test_a_solid_tetrahedron_still_gives_a_region(self):
        # The guard must not fire on a tetrahedron that has volume.
        solid = array([[0.0, 1.0, 0.0, 0.0],
                       [0.0, 0.0, 1.0, 0.0],
                       [0.0, 0.0, 0.0, 1.0]])
        bounds = array([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
        for kernel in (tetrahedron_box_intersection,
                       python_kernel.tetrahedron_box_intersection):
            (_, found) = kernel(solid, bounds, 1e-9)
            self.assertEqual(found.shape[1], 1,
                             f"{kernel} gave {found.shape[1]} tetrahedra for a"
                             f" solid one")

    def test_the_python_kernel_returns_no_region(self):
        # `_pycore`'s own function, not the name exported from `euclib.utils`:
        # that one is the *dispatched* kernel, which is the C one wherever the
        # extension is loaded, and comparing it with itself would prove nothing.
        (vertices, found) = python_kernel.tetrahedron_box_intersection(
            self.FLAT, self.BOX, 1.814e-07)
        self.assertEqual(found.shape[1], 0,
                         "a tetrahedron of no volume enclosed a region")
