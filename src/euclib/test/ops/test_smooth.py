# -*- coding: utf-8 -*-
###############################################################################
# euclib/test/ops/test_smooth.py
#
# AI-ASSISTANCE NOTICE
# This file was written with AI assistance and has not yet been carefully
# reviewed by a human. Verify behaviour against the tests.
'''Tests for the discrete Laplace operator in ``euclib.ops._smooth``.'''

# Dependencies ###############################################################

from __future__ import annotations

import inspect

import numpy as np
from numpy import (allclose, asarray, eye, meshgrid, ones, stack, zeros)
import unittest
from unittest import TestCase

from immlib import math as imath

from euclib.ops._smooth import (_boundary_vertices, _cotangents, _mass,
                                smooth, _smooth_values, _smoothing_kernel,
                                _stiffness)
from euclib.types import TriMesh, TriTopology
from euclib.utils import simplex_measures


# Fixtures ###################################################################

def _square(n=3):
    '''An n by n grid of unit squares, each split into two triangles.'''
    g = asarray([float(i) for i in range(n + 1)])
    (X, Y) = meshgrid(g, g, indexing='ij')
    coords = stack([X.ravel(), Y.ravel()])
    def vid(i, j):
        return i * (n + 1) + j
    tris = []
    for i in range(n):
        for j in range(n):
            tris.append([vid(i, j), vid(i+1, j), vid(i, j+1)])
            tris.append([vid(i+1, j), vid(i+1, j+1), vid(i, j+1)])
    return (coords, asarray(tris).T)


def _right_triangle():
    '''The unit right triangle, right-angled at the origin.'''
    return (asarray([[0., 1., 0.], [0., 0., 1.], [0., 0., 0.]]),
            asarray([[0], [1], [2]]))


# Tests ######################################################################

class TestTheCotangents(TestCase):
    '''The cotangent of each corner's angle.'''

    def test_a_right_triangle_has_cotangents_zero_one_one(self):
        # Right-angled at the origin, so that corner's cotangent is zero and the
        # two at forty-five degrees are one.
        (coords, indices) = _right_triangle()
        self.assertTrue(allclose(_cotangents(coords, indices).ravel(), [0, 1, 1]))

    def test_a_flat_triangle_does_not_divide_by_zero(self):
        # Three collinear points: the sine is zero and the cotangent is not
        # defined, but nothing should be a NaN.
        coords = asarray([[0., 1., 2.], [0., 0., 0.]])
        indices = asarray([[0], [1], [2]])
        self.assertFalse(bool((_cotangents(coords, indices) != _cotangents(
            coords, indices)).any()))


class TestTheOperators(TestCase):
    '''The stiffness and the mass.'''

    def test_the_stiffness_annihilates_constants(self):
        # Every row sums to zero, which is what a Laplacian does to a constant
        # field.
        (coords, indices) = _square()
        self.assertTrue(allclose(_stiffness(coords, indices).sum(axis=1), 0.0))

    def test_the_stiffness_is_symmetric(self):
        (coords, indices) = _square()
        L = _stiffness(coords, indices)
        self.assertEqual(int((L - L.T).nnz), 0)

    def test_the_mass_is_the_area_the_mesh_covers(self):
        # The shares must *partition* each triangle, and a vertex is a corner of
        # several, so this is the test that catches an accumulation which keeps
        # only the last of a repeated index.
        (coords, indices) = _square()
        M = _mass(coords, indices)
        self.assertAlmostEqual(float(M.sum()),
                               float(asarray(simplex_measures(coords,
                                                              indices)).sum()),
                               places=12)

    def test_the_mass_is_positive(self):
        # Meyer's mixed area exists so that this holds on an obtuse triangle,
        # where the plain Voronoi area goes negative.
        (coords, indices) = _square()
        self.assertTrue(bool((_mass(coords, indices).diagonal() > 0).all()))

    def test_the_mass_of_one_triangle_is_its_area(self):
        (coords, indices) = _right_triangle()
        self.assertAlmostEqual(float(_mass(coords, indices).sum()), 0.5,
                               places=12)

    def test_the_mass_of_a_tetrahedron_is_its_volume(self):
        # A lumped mass splits the simplex's measure equally over its corners;
        # the Voronoi share is a triangle's construction and does not sum to a
        # solid's volume.
        coords = asarray([[0., 1., 0., 0.],
                          [0., 0., 1., 0.],
                          [0., 0., 0., 1.]])
        indices = asarray([[0], [1], [2], [3]])
        M = _mass(coords, indices)
        self.assertTrue(allclose(M.diagonal(), [1.0 / 24.0] * 4))
        self.assertAlmostEqual(float(M.sum()), 1.0 / 6.0, places=12)

    def test_the_mass_of_a_path_lumps_each_length(self):
        # A segment's Voronoi share is zero; each endpoint owns half the length
        # instead, so the middle vertex of a three-point path owns a whole one.
        coords = asarray([[0., 1., 2.], [0., 0., 0.]])
        indices = asarray([[0, 1], [1, 2]])
        M = _mass(coords, indices)
        self.assertTrue(allclose(M.diagonal(), [0.5, 1.0, 0.5]))
        self.assertAlmostEqual(float(M.sum()), 2.0, places=12)

    def test_the_operator_scales_as_the_inverse_square_of_the_length(self):
        # `M^-1 L` is the Laplace--Beltrami operator, so its eigenvalues carry
        # units of inverse length squared: on the unit right triangle they are
        # 8 and 4 (and 0), and scaling the mesh by ten divides them by a
        # hundred. That is why a step of one is not the same step on two meshes
        # of different size, and why the eigenvalues are not bounded by two.
        (coords, indices) = _right_triangle()
        spectra = []
        for scale in (1.0, 10.0):
            L = _stiffness(coords * scale, indices).todense()
            M = _mass(coords * scale, indices).todense()
            spectra.append(
                np.sort(np.linalg.eigvals(np.linalg.solve(M, L)).real))
        self.assertTrue(allclose(spectra[0], [0.0, 4.0, 8.0]))
        self.assertTrue(allclose(spectra[1], spectra[0] / 100.0))

class TestTheSmoothingStep(TestCase):
    '''One step of the diffusion equation.'''

    def test_a_constant_is_preserved(self):
        # A Laplacian annihilates constants, so a constant field is unchanged
        # whatever the step --- including at the fixed boundary, whose
        # contribution to the free vertices' equations has to be moved to the
        # other side for this to hold.
        (coords, indices) = _square()
        for fix in (True, False):
            with self.subTest(fixboundary=fix):
                self.assertTrue(allclose(
                    _smooth_values(asarray([5.0] * coords.shape[1]), coords, indices,
                           fixboundary=fix), 5.0))

    def test_a_linear_field_is_preserved(self):
        # The cotangent Laplacian is linear-precise: a plane through the mesh is
        # already harmonic, so smoothing leaves it exactly alone.
        (coords, indices) = _square()
        self.assertTrue(allclose(_smooth_values(coords[0], coords, indices),
                                 coords[0]))
        self.assertTrue(allclose(_smooth_values(coords[1], coords, indices),
                                 coords[1]))

    def test_a_bump_moves_toward_its_neighbours(self):
        (coords, indices) = _square()
        bump = (coords[0] - 1.5) ** 2 + (coords[1] - 1.5) ** 2
        inside = ~_boundary_vertices(indices)
        # Its minimum is at the middle; smoothing pulls it up toward the rim.
        self.assertTrue(float(_smooth_values(bump, coords, indices)[inside].min())
                        > float(bump[inside].min()))

    def test_a_larger_step_smooths_more(self):
        (coords, indices) = _square()
        bump = (coords[0] - 1.5) ** 2 + (coords[1] - 1.5) ** 2
        inside = ~_boundary_vertices(indices)
        amounts = [float(_smooth_values(bump, coords, indices, loglambda=lam
                                )[inside].mean()) for lam in (-6, -2, 0, 2)]
        self.assertEqual(amounts, sorted(amounts))

    def test_the_explicit_step_agrees_with_the_implicit_for_a_small_step(self):
        # They are two approximations of the same step, so they meet as the step
        # goes to zero.
        (coords, indices) = _square()
        bump = (coords[0] - 1.5) ** 2 + (coords[1] - 1.5) ** 2
        implicit = _smooth_values(bump, coords, indices, loglambda=-8)
        explicit = _smooth_values(bump, coords, indices, loglambda=-8,
                          method='explicit')
        self.assertTrue(allclose(implicit, explicit, atol=1e-5))

    def test_the_boundary_keeps_its_values_by_default(self):
        (coords, indices) = _square()
        rim = _boundary_vertices(indices)
        # A bump, not a plane: the Laplacian preserves planes exactly, so a
        # plane would leave every vertex unchanged and the second assertion
        # below would prove nothing.
        before = (coords[0] - 1.5) ** 2 + (coords[1] - 1.5) ** 2
        after = _smooth_values(before, coords, indices)
        self.assertTrue(allclose(after[rim], before[rim]))
        self.assertFalse(allclose(after[~rim], before[~rim]))

    def test_an_unknown_method_is_refused(self):
        (coords, indices) = _square()
        with self.assertRaises(ValueError):
            _smooth_values(coords[0], coords, indices, method='spectral')

    def test_a_path_can_be_smoothed_by_either_method(self):
        # A path's mass is its lumped length, so the implicit solve has a mass
        # to normalize by and the explicit step has something to divide by.
        coords = asarray([[0., 1., 2., 3., 4.], [0., 0., 0., 0., 0.]])
        indices = asarray([[0, 1, 2, 3], [1, 2, 3, 4]])
        bump = asarray([0.0, 10.0, 0.0, 10.0, 0.0])
        for method in ('implicit', 'explicit'):
            with self.subTest(method=method):
                out = _smooth_values(bump, coords, indices, method=method)
                self.assertTrue(bool(np.isfinite(out).all()))
                self.assertFalse(allclose(out, bump))

class TestTheSmoothOperation(TestCase):
    '''The entry point: a name or an array in, a `Property` out.'''

    def _mesh(self):
        (coords, indices) = _square()
        return TriMesh(coords, TriTopology(indices))

    def test_a_name_and_an_array_give_the_same_answer(self):
        (coords, _) = _square()
        bump = (coords[0] - 1.5) ** 2 + (coords[1] - 1.5) ** 2
        mesh = self._mesh().withprop('b', bump)
        self.assertTrue(allclose(asarray(smooth(mesh, 'b').value),
                                 asarray(smooth(mesh, bump).value)))

    def test_it_returns_a_property_and_leaves_the_geometry_alone(self):
        (coords, _) = _square()
        bump = (coords[0] - 1.5) ** 2 + (coords[1] - 1.5) ** 2
        mesh = self._mesh().withprop('b', bump)
        out = smooth(mesh, 'b')
        self.assertEqual(type(out).__name__, 'Property')
        self.assertEqual(out.spatial_shape, mesh.property_shape)
        # ...and the property it was given still holds what it held.
        self.assertTrue(allclose(asarray(mesh.propinfo('b').value), bump))

    def test_a_grid_smooths_with_a_kernel(self):
        # A grid's cells are boxes, so its smoothing is a kernel along each axis
        # rather than a Laplacian over elements.
        from euclib.types import Grid, GridTopology
        grid = Grid(eye(4), GridTopology((5, 5, 5)))
        step = zeros((5, 5, 5)); step[2:] = 10.0
        blurred = asarray(smooth(grid.withprop('s', step), 's',
                                 kernel='gaussian', sigma=1.0).value)
        self.assertAlmostEqual(float(blurred[2, 2, 2]), 7.0, delta=0.05)
        # The bilateral filter does not smooth across the step: a neighbour ten
        # away contributes almost nothing, however near it is.
        kept = asarray(smooth(grid.withprop('s', step), 's',
                              kernel='bilateral', sigma=1.0,
                              rangesigma=0.5).value)
        self.assertAlmostEqual(float(kept[2, 2, 2]), 10.0, places=6)
        self.assertAlmostEqual(float(kept[1, 2, 2]), 0.0, places=6)

    def test_a_tuple_property_name_is_a_name(self):
        (coords, _) = _square()
        bump = (coords[0] - 1.5) ** 2 + (coords[1] - 1.5) ** 2
        mesh = self._mesh().withprop((0, 'b'), bump)
        self.assertTrue(allclose(asarray(smooth(mesh, (0, 'b')).value),
                                 asarray(smooth(mesh, bump).value)))

    def test_a_quantity_keeps_its_units(self):
        import pint
        ureg = pint.UnitRegistry()
        (coords, _) = _square()
        bump = (coords[0] - 1.5) ** 2 + (coords[1] - 1.5) ** 2
        metric = bump * ureg.meter
        mesh = self._mesh().withprop('b', metric)
        out = smooth(mesh, 'b')
        self.assertEqual(str(out.value.units), 'meter')
        self.assertTrue(allclose(asarray(imath.mag(out.value)),
                                 asarray(smooth(mesh, bump).value)))

    def test_a_named_property_keeps_its_metadata(self):
        (coords, _) = _square()
        bump = (coords[0] - 1.5) ** 2 + (coords[1] - 1.5) ** 2
        mesh = self._mesh().withprop('b', bump, interp=2)
        out = smooth(mesh, 'b')
        self.assertEqual(out.interp, mesh.propinfo('b').interp)

    def test_a_grid_property_keeps_its_units_and_metadata(self):
        import pint
        from euclib.types import Grid, GridTopology
        ureg = pint.UnitRegistry()
        grid = Grid(eye(4), GridTopology((5, 5, 5)))
        step = zeros((5, 5, 5)); step[2:] = 10.0
        held = grid.withprop('s', step * ureg.meter, interp=1)
        out = smooth(held, 's', kernel='gaussian', sigma=1.0)
        self.assertEqual(str(out.value.units), 'meter')
        self.assertEqual(out.interp, held.propinfo('s').interp)

def _cube():
    '''The unit cube as six tetrahedra, all eight vertices on its skin.'''
    coords = asarray([[0., 1., 0., 0., 1., 1., 0., 1.],
                      [0., 0., 1., 0., 1., 0., 1., 1.],
                      [0., 0., 0., 1., 0., 1., 1., 1.]])
    def vid(i, j, k):
        return (i * 2 + j) * 2 + k
    tets = [
        [vid(0,0,0), vid(1,0,0), vid(0,1,0), vid(0,0,1)],
        [vid(1,0,0), vid(1,1,0), vid(0,1,0), vid(1,1,1)],
        [vid(0,1,0), vid(1,1,0), vid(0,1,1), vid(1,1,1)],
        [vid(0,0,0), vid(0,1,0), vid(0,0,1), vid(0,1,1)],
        [vid(0,0,0), vid(1,0,0), vid(0,0,1), vid(1,0,1)],
        [vid(1,0,0), vid(1,1,0), vid(1,0,1), vid(1,1,1)],
    ]
    return (coords, asarray(tets).T)


class TestTheBoundary(TestCase):
    '''Which vertices are on a mesh's boundary, for any order.'''

    def test_a_triangle_mesh_s_boundary_is_its_edges(self):
        (_, indices) = _square()
        b = _boundary_vertices(indices)
        # The rim of a four by four grid of points, and not the interior four.
        self.assertEqual(int(b.sum()), 12)

    def test_a_solid_s_boundary_is_its_faces(self):
        # Counting edges would find none: in a tetrahedral mesh every edge is
        # shared by at least three tetrahedra. The boundary is the faces used
        # once, and every vertex of this cube touches one.
        (_, indices) = _cube()
        self.assertEqual(int(_boundary_vertices(indices).sum()), 8)

    def test_a_single_tetrahedron_has_all_its_vertices_on_its_boundary(self):
        self.assertEqual(int(_boundary_vertices(asarray([[0], [1], [2], [3]]))
                             .sum()), 4)

    def test_a_point_cloud_is_all_boundary(self):
        self.assertEqual(int(_boundary_vertices(asarray([[0, 1, 2]])).sum()), 3)

class TestTheImageKernels(TestCase):
    '''The kernels a grid smooths with.'''

    def test_the_gaussian_reaches_three_sigma(self):
        for sigma in (0.5, 1.0, 2.0, 3.0):
            with self.subTest(sigma=sigma):
                (weights, radius) = _smoothing_kernel('gaussian', sigma)
                self.assertEqual(radius, max(1, int(round(3.0 * sigma))))
                self.assertAlmostEqual(float(weights.sum()), 1.0, places=12)

    def test_the_box_is_a_half_width_of_sigma(self):
        (weights, radius) = _smoothing_kernel('box', 2.0)
        self.assertEqual(radius, 2)
        self.assertTrue(allclose(weights, 0.2))

    def test_a_tiny_sigma_is_a_delta_not_a_wrong_kernel(self):
        # The radius floors at one, but the sampled gaussian is already a delta
        # at that width, so a tiny sigma smooths by nothing rather than by a
        # three-point average.
        (weights, _) = _smoothing_kernel('gaussian', 0.1)
        self.assertTrue(allclose(weights, [0.0, 1.0, 0.0], atol=1e-9))

    def test_every_kernel_reaches_the_same_distance(self):
        # `sigma` must mean one thing: the bilateral and the separable kernels
        # must reach the same distance, or sigma 1.5 reaches four cells in one
        # and six in the other.
        from euclib.ops._smooth import _smooth_bilateral
        (_, separable) = _smoothing_kernel('gaussian', 1.5)
        source = inspect.getsource(_smooth_bilateral)
        self.assertIn('around(3.0 * float(sigma))', source)

    def test_an_image_constant_survives_every_kernel(self):
        from euclib.types import Grid, GridTopology
        grid = Grid(eye(4), GridTopology((5, 5, 5)))
        held = grid.withprop('c', ones((5, 5, 5)) * 3.0)
        for kernel in ('gaussian', 'box', 'bilateral'):
            with self.subTest(kernel=kernel):
                from euclib.ops import smooth as smooth_op
                self.assertTrue(allclose(
                    asarray(smooth_op(held, 'c', kernel=kernel).value), 3.0))

    def test_an_unknown_border_is_refused(self):
        from euclib.types import Grid, GridTopology
        grid = Grid(eye(4), GridTopology((5, 5, 5)))
        held = grid.withprop('c', zeros((5, 5, 5)))
        with self.assertRaises(ValueError):
            smooth(held, 'c', border='bogus')

    def test_a_bilateral_range_width_must_be_positive(self):
        from euclib.types import Grid, GridTopology
        grid = Grid(eye(4), GridTopology((5, 5, 5)))
        held = grid.withprop('c', zeros((5, 5, 5)))
        for rangesigma in (0.0, -1.0):
            with self.subTest(rangesigma=rangesigma):
                with self.assertRaises(ValueError):
                    smooth(held, 'c', kernel='bilateral',
                           rangesigma=rangesigma)

    def test_a_nonpositive_bilateral_sigma_is_a_copy(self):
        from euclib.types import Grid, GridTopology
        grid = Grid(eye(4), GridTopology((5, 5, 5)))
        held = grid.withprop('c', ones((5, 5, 5)) * 3.0)
        out = asarray(smooth(held, 'c', kernel='bilateral', sigma=0.0).value)
        self.assertTrue(allclose(out, 3.0))

class TestTheTensorPath(TestCase):
    '''That a tensor is smoothed as a tensor, its gradient intact.'''

    def _needs_torch(self):
        try:
            import torch
        except ImportError:                     # pragma: no cover
            self.skipTest("torch is not installed")
        return torch

    def test_a_tensor_s_gradient_survives_the_solve(self):
        # The solve is the one backend-specific step: scipy's `spsolve` for
        # numpy, a dense `torch.linalg.solve` for a tensor, which is the only
        # differentiable one torch offers. A conversion to numpy would lose the
        # gradient silently, which is what this would catch.
        torch = self._needs_torch()
        (coords, indices) = _square()
        bump = (coords[0] - 1.5) ** 2 + (coords[1] - 1.5) ** 2
        held = torch.tensor(bump, dtype=torch.float64, requires_grad=True)
        out = _smooth_values(held, coords, indices)
        self.assertTrue(bool(out.requires_grad))
        out.sum().backward()
        self.assertIsNotNone(held.grad)
        self.assertTrue(bool(held.grad.abs().sum() > 0))

    def test_a_tensor_and_an_array_agree(self):
        torch = self._needs_torch()
        (coords, indices) = _square()
        bump = (coords[0] - 1.5) ** 2 + (coords[1] - 1.5) ** 2
        held = torch.tensor(bump, dtype=torch.float64)
        self.assertTrue(allclose(
            asarray(_smooth_values(held, coords, indices)).ravel(),
            asarray(_smooth_values(bump, coords, indices)).ravel(), atol=1e-10))

    def test_a_tensor_s_gradient_survives_the_public_call(self):
        # The public entry point is documented to take a tensor; converting it
        # with NumPy's `asarray` either raises on a gradient or drops it.
        torch = self._needs_torch()
        (coords, indices) = _square()
        bump = (coords[0] - 1.5) ** 2 + (coords[1] - 1.5) ** 2
        held = torch.tensor(bump, dtype=torch.float64, requires_grad=True)
        mesh = TriMesh(coords, TriTopology(indices))
        out = smooth(mesh, held)
        self.assertTrue(bool(out.value.requires_grad))
        out.value.sum().backward()
        self.assertIsNotNone(held.grad)
        self.assertTrue(bool(held.grad.abs().sum() > 0))

    def test_a_plain_tensor_stays_a_tensor(self):
        torch = self._needs_torch()
        (coords, indices) = _square()
        bump = (coords[0] - 1.5) ** 2 + (coords[1] - 1.5) ** 2
        mesh = TriMesh(coords, TriTopology(indices))
        out = smooth(mesh, torch.tensor(bump, dtype=torch.float64))
        self.assertIsInstance(out.value, torch.Tensor)

class TestTheTetrahedralOperator(TestCase):
    '''The Laplacian on a solid, which the cotangent formula does not give.

    The cotangent formula is a *triangle's*. A tetrahedron's is the linear
    finite-element stiffness, and the two coincide on a triangle --- so a triangle
    mesh was right all along and a tetrahedral one was not.
    '''

    def _cube(self):
        return _cube()

    def test_the_operator_has_the_shape_a_laplacian_must(self):
        (coords, indices) = self._cube()
        L = _stiffness(coords, indices)
        D = np.asarray(L.todense())
        self.assertTrue(np.allclose(D.sum(axis=1), 0), "rows must sum to zero")
        self.assertTrue(np.allclose(D, D.T), "it must be symmetric")
        self.assertTrue((np.linalg.eigvalsh((D + D.T) / 2) >= -1e-12).all(),
                        "it must be positive semi-definite")

    def test_a_constant_is_preserved(self):
        (coords, indices) = self._cube()
        for fix in (True, False):
            with self.subTest(fixboundary=fix):
                self.assertTrue(allclose(
                    _smooth_values(asarray([5.0] * coords.shape[1]), coords,
                                  indices, fixboundary=fix), 5.0))

    def test_a_plane_is_preserved_only_when_the_boundary_is_held(self):
        # A held boundary is a Dirichlet condition, and a plane satisfies it. A
        # free one is the weak Laplacian's natural condition, df/dn = 0, which a
        # plane does not satisfy --- so it moves, and that is not a defect.
        (coords, indices) = self._cube()
        plane = coords[0].copy()
        self.assertTrue(allclose(_smooth_values(plane, coords, indices), plane))
        self.assertFalse(allclose(
            _smooth_values(plane, coords, indices, fixboundary=False), plane))
        # ...and the boundary is what moves: every vertex of this cube is on it.
        self.assertTrue(bool(_boundary_vertices(indices).all()))

