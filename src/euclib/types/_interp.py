# -*- coding: utf-8 -*-
###############################################################################
# euclib/types/_interp.py
#
# AI-ASSISTANCE NOTICE
# This file was written with AI assistance and has not yet been carefully
# reviewed by a human. Verify behaviour against the tests.
'''The interpolation engine: reading a property at arbitrary positions.

Every geometric object can already say where a position lies in its own terms
--- that is what ``to_local`` is for --- so interpolation is mostly bookkeeping:
convert the position to local coordinates, find the components whose values bear
on it, combine those values, and decide what to do about the positions for which
no answer exists.

Three pieces of metadata govern the last step, and they are the reason a
property carries metadata at all:

``interp``
    How to combine the values of the components around a position. Order 0
    takes the value of the nearest; order 1 blends them linearly by distance;
    orders 2 and 3 fit a polynomial of that degree, which needs derivative data
    because an element's values alone do not determine it. The *method* says
    how that fit is made --- the monomial basis by least squares, or the Bernstein
    control values that keep two elements agreeing on a shared face --- with a
    fit for each element: the segment, the triangle, and the tetrahedron, plus
    the split-element and Catmull–Rom methods for the triangle.
``mask``
    Which components' values are missing. A masked component poisons any blend
    that would have drawn on it, so that a value is never invented from data
    the user marked as absent.
``null``
    What to report when there is no answer: for a position outside the object
    when ``extrap`` is ``None``, and for any result that a mask poisons.

``extrap`` decides the case of a position outside the object. ``None`` reports
the null value; 0 reports the value at the nearest position *on* the object,
which is exactly what the local coordinate already names, so it needs no further
work.
'''

# Dependencies ###############################################################

from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations, product
from math import factorial

from numpy import (
    arange, argsort, asarray, broadcast_to, clip, concatenate, einsum, eye,
    finfo, flatnonzero, floor, linalg, maximum, minimum, moveaxis, ones, prod,
    ravel_multi_index, sqrt, stack, unique, where, zeros)

# ``immlib.math`` under a short name, as the backend-following operations are
# called qualified: this module uses numpy's ``where`` for its own arithmetic
# (which is numpy's and stays numpy's) and immlib's for the interpolation's,
# and the two must not be confused.
import immlib.math as im
from immlib import to_array

from ..abc import SimplexGeometry, as_coords, is_loc, supported_interp
from ..abc._property import (
    normalize_border,
    INTERP_SUPPORTED, UNSET, normalize_interp)
from . import _bspline, _clough_tocher, _powell_sabin
from ._geom import Grid, SegPath, TetMesh, TriMesh
from ._transform import _in_units


#: Relative tolerance for deciding that a position lies on a geometry.
TOLERANCE = 1e-9

#: Tolerance, in cells, for a grid position that lies within the grid.
GRID_TOLERANCE = 1e-9

#: The relative size below which a direction a stencil spans counts as not
#: spanned at all, when the gradient estimate decides how many dimensions its
#: fit can rely on.
_RANK_TOLERANCE = 1e-9

#: The interpolation methods whose derivative `interpolate_gradient` reports.
#: The others are recognized and interpolated, but their fits have no derivative
#: written yet, so asking one for a gradient says so rather than failing
#: somewhere deeper.
DIFFERENTIABLE = ('polynomial', 'bezier', 'catmull-rom', 'powell-sabin',
                  'clough-tocher')

#: The methods whose *second* derivative is written. A method may answer for the
#: gradient and not for the hessian --- the split schemes' patches are built
#: piece by piece, and the second derivative of one is a separate construction
#: from the first.
HESSIAN_DIFFERENTIABLE = ('polynomial', 'bezier', 'catmull-rom',
                          'powell-sabin', 'clough-tocher')

#: How many coordinates the gradient estimate advances together in one block.
#: A block gives a stack of designs of shape ``(B, M, W)``, which is what the
#: estimate's memory is spent on: at three thousand coordinates, a dozen nodes
#: per stencil, and ten monomials, that is a few megabytes.
_ESTIMATE_BLOCK = 3072

#: The rounding of the floating-point type the fits are done in, which is what
#: decides a singular value small enough to be one direction a stencil does not
#: really span. It is the tolerance NumPy's own rank and solve use.
_FLOAT_EPSILON = float(finfo('float64').eps)


# Positions ##################################################################


def is_local_at(at, topo, /):
    '''Determines whether an ``at`` argument names local coordinates.

    Local coordinates are always supplied unambiguously, and what makes them
    unambiguous is the *names* they are given under. A ``Loc`` is local by
    construction. A mapping is local when its keys are the local coordinate
    type's field names --- ``{'sx': 0, 'sy': 0}`` --- and global when they are
    the coordinate names ``x``, ``y``, and ``z``: a grid's local coordinates
    and its global ones are both ``(D, Q)`` matrices, so only the names can
    tell them apart. A bare array is taken to be global.

    Parameters
    ----------
    at : object
        The ``at`` argument.
    topo : Topology
        The geometry's topology.

    Returns
    -------
    bool
        ``True`` if ``at`` names local coordinates.
    '''
    if is_loc(at):
        return True
    if isinstance(at, Mapping):
        return set(at) == set(topo.Loc._fields)
    return False


def to_query(at, /):
    '''Returns an ``at`` argument as a matrix of global positions.

    A mapping is read as a coordinate tuple, so ``{'x': 0, 'y': 0}`` is the
    position ``(0, 0)``. The keys must be coordinate names, and the conversion
    is ``as_coords``'s, which is also what a geometry's own coordinates are
    given through.

    Parameters
    ----------
    at : array-like or mapping
        The positions.

    Returns
    -------
    array-like
        A ``(D, Q)`` matrix of positions.
    '''
    if isinstance(at, Mapping):
        return as_coords(at)
    if not hasattr(at, 'shape'):
        return asarray(at)
    return at.reshape(-1, 1) if at.ndim == 1 else at


def to_loc(geom, at, /):
    '''Expresses an ``at`` argument in a geometry's local coordinates.

    Parameters
    ----------
    geom : Geometry
        The geometry to locate positions within.
    at : object
        Local coordinates, or a ``(D, Q)`` matrix of global positions.

    Returns
    -------
    loc : LocMixin
        The local coordinates.
    outside : numpy.ndarray or None
        A boolean vector marking the positions that fall outside the geometry,
        or ``None`` when ``at`` was given as local coordinates --- in which case
        every position is on the object by construction.
    '''
    if is_local_at(at, geom.topo):
        return (geom.topo.check_loc(at), None)
    query = to_query(at)
    # A position of the wrong dimension is refused here rather than left to fail
    # inside the search, where a caller cannot tell what went wrong: it reaches
    # the spatial index and comes back as a broadcasting error about shapes.
    if query.ndim != 2 or query.shape[0] != geom.dim:
        raise ValueError(
            f"a position in this geometry has {geom.dim} dimensions, so `at`"
            f" must be a ({geom.dim}, Q) matrix; found shape"
            f" {tuple(query.shape)}")
    loc = geom.to_local(query)
    return (loc, _outside(geom, query, loc))


def _outside(geom, query, loc, /):
    '''Marks the positions of a query that fall outside a geometry.

    For a simplex geometry the test is whether reconstructing the position from
    its local coordinate returns the position itself: ``to_local`` answers every
    query with the nearest position *on* the object, so a query that was already
    on it is the one that comes back. For a grid the test is whether the index
    coordinate left the grid's extent, since a grid's affine is defined
    everywhere.

    A point cloud is the extreme case of the same rule: its points have no
    interior, so the only positions *on* it are the points themselves, and every
    other position is answered by the null value unless extrapolation was asked
    for.
    '''
    if isinstance(geom, Grid):
        parts = [_flat(getattr(loc, f)) for f in loc._fields]
        bad = zeros(parts[0].shape, dtype=bool)
        for (p, s) in zip(parts, geom.shape):
            # An index names a cell's center, so the grid's region runs from
            # half a step before the first center to half a step past the last.
            bad |= (p < -0.5 - GRID_TOLERANCE) | (
                p > (s - 0.5) + GRID_TOLERANCE)
        return bad
    # The test is a *mask*, not a quantity: nothing downstream is
    # differentiable with respect to it, so the positions and the reconstruction
    # are taken as plain arrays. `to_array` detaches, which is what a tensor
    # needs here and a numpy array does not notice.
    back = im.to_array(geom.to_global(loc))
    diff = im.to_array(query) - back
    d2 = (diff * diff).sum(axis=0)
    scale = float(abs(back).max()) if back.size else 1.0
    tol = TOLERANCE * max(scale, 1.0)
    return d2 > tol * tol


def _flat(x, /):
    '''Returns a value as a 1-dimensional array, in its own backend.

    A position may be a tensor that requires a gradient, and the weights an
    interpolation builds are functions of the positions --- so this ravels
    through immlib and hands the array back as it is, rather than converting it
    to numpy and cutting the gradient off at the entrance.
    '''
    return im.mag(im.ravel(x))


# Interpolation ##############################################################


def _interp_prism_stack(geom, prop, loc, method, order, name, /, **kw):
    '''A prism's property read through the stack of its own elevations.

    A prism property may name a *vector* of elevations --- more layers than the
    geometry has surfaces --- and the way those interpolate is the stack of
    tetrahedra between them. That stack is a `TetMesh` like any other, so the
    answer is the stack's own interpolation with the property's values put onto
    its vertices: the blend between two elevation layers is the one the
    tetrahedral methods already give, at whatever order they are asked for.

    A property whose elevations are a *matrix* --- one elevation per position,
    which is rare --- has no single stack to build and is not routed here.

    Returns
    -------
    array-like
        The values, with the property's channel dimensions leading.
    '''
    from ._geom import _prism_layer_values
    elevations = asarray(geom.elevations[name])
    stack = geom.tetlayer(elevations)
    # The values are per triangle, per elevation, per corner; the stack's
    # vertices are per coordinate, so they are distributed onto it.
    values = _prism_layer_values(prop.value, geom.topo.indices,
                                _stack_coord_count(stack, elevations))
    # The stack's coordinates are one flat axis rather than a layer and a
    # coordinate --- layer `k`'s vertex `i` is `k * count + i`, which is the
    # order `_tetlayer` builds them in and `_prism_tetrahedra` reads them in.
    # The stack is read by the shared simplex path, which answers in bare
    # magnitudes, so the units are dropped here rather than carried into a
    # multiplication that would mix registries.
    values = im.mag(values.reshape(values.shape[:-2] + (-1,)))
    carried = stack.withprop(PRISM_STACK_NAME, values)
    where = geom.to_global(loc)
    return carried.prop(PRISM_STACK_NAME, at=where, interp=(method, order),
                        **kw)


#: The name the stack carries a prism property's values under. A stack is built
#: for the elevations a property names and cached, so this is written to a *new*
#: mesh every time and never to the cached one.
PRISM_STACK_NAME = '__euclib_prism_stack__'


def _stack_coord_count(stack, elevations, /):
    '''How many coordinates one layer of a stack has.'''
    total = asarray(stack.coords).shape[1]
    return total // int(asarray(elevations).size)


def _fitted_gradient(geom, prop, order, gradient, name, /):
    '''The gradient a fit above linear should use, or ``None`` for none.

    The fits above linear need derivative data: an element's values alone do not
    determine a quadratic or a cubic. A caller's gradient overrides the
    property's, and a property that carries none has one estimated from the
    values around the geometry.

    Parameters
    ----------
    geom : Geometry
        The geometry the property belongs to.
    prop : Property
        The property being read.
    order : int
        The order of the interpolation being asked for.
    gradient : array-like, None, or Ellipsis
        A caller's gradient. ``Ellipsis``, the default, means none was given.
    name : hashable or None
        The property's name, which is what tells whether a prism's property is
        read through its stack of tetrahedra.

    Returns
    -------
    gradient : array-like or None
        The gradient to fit through, handed back rather than converted --- like
        the values, it may be a tensor, and the fits are written to take one.
    '''
    # A grid has no `order` and needs no gradient: every method it supports is a
    # generalised *value*, so the estimate is not merely unused but meaningless
    # there.
    if order < 2 or getattr(geom, 'order', None) not in (1, 2, 3):
        return None
    if _reads_through_a_stack(geom, name):
        # The stack of tetrahedra is what answers, and it estimates its own
        # gradient from the values on its own vertices. One estimated on the
        # prism's surfaces would be the derivative of a different function, and
        # one the property carries is shaped for the prism's coordinates rather
        # than the stack's --- so neither is used, and a caller who supplied one
        # is told rather than quietly overruled.
        if gradient is not UNSET and gradient is not None:
            raise ValueError(
                f"the gradient of {name!r} was supplied, but this prism's"
                f" properties are read through the stack of their elevations,"
                f" which estimates a gradient of its own; the supplied one is"
                f" shaped for the prism's coordinates and cannot be used")
        return None
    if gradient is not UNSET and gradient is not None:
        return gradient
    if prop.gradient is not None:
        return prop.gradient
    return estimate_gradient(geom, prop, order)


def interpolate(geom, prop, at, /, interp=UNSET, extrap=UNSET, null=UNSET,
                mask=UNSET, border=UNSET, gradient=UNSET, name=None):
    '''Reads a property at a set of positions.

    Parameters
    ----------
    geom : Geometry
        The geometry that the property belongs to.
    prop : Property
        The property to read.
    at : object
        Local coordinates, or a ``(D, Q)`` matrix of global positions.
    interp : str, int, tuple, None, or Ellipsis, optional
        The interpolation, overriding the property's own.
    extrap : None or int, optional
        How to treat positions outside the geometry, overriding the property's
        own.
    null : object, optional
        The value to report when there is no answer, overriding the property's
        own.
    mask : array-like or None, optional
        A mask, overriding the property's own.
    border : str or None, optional
        How a *grid*'s interpolation continues the data past its own edges,
        overriding the property's own: ``'constant'``, ``'half-symmetric'`` or
        ``'whole-symmetric'``. A kernel wider than one cell reaches outside the
        grid near an edge, and this is what it finds there. It is ignored by
        every geometry that is not a grid, whose elements supply their own
        neighbours and have no edge to be continued past.
    gradient : array-like or None, optional
        The gradient the fit should use, overriding any the property carries.
        An explicit ``None``, like leaving the argument out, means the property's
        own is not used and one is estimated from the values. Only the fits that
        need derivative data consult it.

    name : str, optional
        The property's *name*. A `Property` does not carry one --- only the
        fields some calc reads exist on a planobject --- and a prism needs it to
        find the elevations the property was given, so the caller, which has the
        name in hand, passes it along.

    Returns
    -------
    array-like
        The property's values, with the property's channel dimensions and one
        value per position.

    Raises
    ------
    NotImplementedError
        If the interpolation is recognized but not yet implemented; see
        ``euclib.abc.INTERP_SUPPORTED``.
    '''
    # Interpolation is a combination with dimensionless weights, so it cannot
    # change a value's units. The arithmetic below works in magnitudes --- every
    # method combines bare numbers --- so the property's value and gradient are
    # reduced here and the units are put back on the result at the end. That
    # also keeps a caller's unit registry away from immlib's.
    units = getattr(prop.value, 'units', None)
    if units is not None:
        fields = {'value': im.mag(prop.value)}
        gradient_value = getattr(prop, 'gradient', None)
        if (gradient_value is not None
                and getattr(gradient_value, 'units', None) is not None):
            fields['gradient'] = im.mag(gradient_value)
        prop = prop.copy(**fields)
    (method, order) = prop.interp if interp is UNSET else normalize_interp(
        interp, prop.vartype)
    if getattr(geom, 'order', None) == 0:
        # A point cloud has no interior, so its interpolation carries no
        # meaning: whatever the property asked for, a position can only be
        # answered with the value of the nearest point.
        (method, order) = ('nearest', 0)
    stacked = _reads_through_a_stack(geom, name)
    if stacked:
        # The stack of tetrahedra is what answers, so the methods on offer are
        # the ones *it* supports, not the prism surface's shorter list.
        supported = supported_interp(geom.topo.tettopo)
    else:
        supported = supported_interp(geom.topo)
    if (method, order) not in supported:
        raise NotImplementedError(
            f"the interpolation ({method!r}, {order}) is not implemented for"
            f" this geometry; it supports {' and '.join(map(str, supported))}")
    extrap = prop.extrap if extrap is UNSET else extrap
    null = prop.null if null is UNSET else null
    mask = prop.mask if mask is UNSET else mask
    border = prop.border if border is UNSET else normalize_border(border)
    # The fits above linear need derivative data: an element's values alone do
    # not determine a quadratic or a cubic. A caller's gradient overrides the
    # property's, and a property that carries none has one estimated from the
    # values around the geometry.
    fitted = _fitted_gradient(geom, prop, order, gradient, name)
    (loc, outside) = to_loc(geom, at)
    if isinstance(geom, Grid):
        (res, drawn) = _interp_grid(geom, prop, loc, method, order, border)
        missed = _masked_grid(mask, drawn)
    elif stacked:
        # A prism with more layers than surfaces: the stack of tetrahedra
        # between them is a `TetMesh`, and the answer is its own interpolation.
        # The mask is per *position* and the stack's coordinates are the same
        # positions, so it carries straight across.
        res = _interp_prism_stack(geom, prop, loc, method, order, name,
                                  mask=mask)
        missed = None
    else:
        (res, corners, drawn) = _interp_simplex(geom, prop, loc, method,
                                               order, fitted)
        missed = _masked_corners(mask, corners, drawn)
    # A position outside the object has no answer unless extrapolation was
    # asked for. Extrapolation of order 0 is the value at the nearest position
    # on the object, which is the value already computed, so it needs nothing.
    if outside is not None and extrap is None:
        missed = outside if missed is None else (missed | outside)
    if missed is not None and missed.any():
        res = _substitute_null(res, missed, null, units)
    if units is not None and getattr(res, 'units', None) is None:
        res = im.quant(res, units)
    return res


def interpolate_gradient(geom, prop, at, /, interp=UNSET, gradient=UNSET,
                         name=None):
    '''Reads the gradient of a property's interpolated field at positions.

    The gradient is of the same field `interpolate` returns: the derivative of
    whatever fit the property's interpolation asks for, in the geometry's own
    coordinates. Below the linear order the field is piecewise constant --- a
    point cloud's, or one read with ``'nearest'`` --- so its gradient is zero
    between the regions where it steps.

    Only a simplex geometry is answered. A grid's interpolation is a separable
    kernel rather than a fit on an element, and a prism's property is read
    through its stack of tetrahedra, so neither has the element-wise derivative
    this reports.

    Parameters
    ----------
    geom : SimplexGeometry
        The geometry the property belongs to.
    prop : Property
        The property to read.
    at : object
        Local coordinates, or a ``(D, Q)`` matrix of global positions.
    interp : str, int, tuple, None, or Ellipsis, optional
        The interpolation, overriding the property's own.
    gradient : array-like, None, or Ellipsis, optional
        The gradient the fit should use, overriding any the property carries.
    name : hashable or None, optional
        The property's name, which only a prism has any use for.

    Returns
    -------
    gradient : numpy.ndarray
        The gradient, shaped ``(C..., D, Q)``: the property's channel
        dimensions, the dimension of the space, and one gradient per position.

    Raises
    ------
    NotImplementedError
        If the geometry has no element-wise derivative, or if the interpolation
        is recognized but not yet implemented.
    '''
    if not isinstance(geom, SimplexGeometry):
        raise NotImplementedError(
            f"a {type(geom).__name__} has no element-wise derivative: its"
            f" interpolation is not a fit on an element, so there is no"
            f" polynomial to differentiate")
    (method, order) = prop.interp if interp is UNSET else normalize_interp(
        interp, prop.vartype)
    if geom.order == 0:
        (method, order) = ('nearest', 0)
    supported = supported_interp(geom.topo)
    if (method, order) not in supported:
        raise NotImplementedError(
            f"the interpolation ({method!r}, {order}) is not implemented for"
            f" this geometry; it supports {' and '.join(map(str, supported))}")
    (loc, _outside) = to_loc(geom, at)
    return _gradient_simplex(geom, prop, loc, method, order, gradient, name)


def _gradient_simplex(geom, prop, loc, method, order, gradient, name, /):
    '''The gradient of a simplex geometry's interpolated field.

    Returns
    -------
    gradient : numpy.ndarray
        Shaped ``(C..., D, Q)``.
    '''
    index = asarray(loc.index)
    corners = geom.topo.indices[:, index]           # (K+1, Q)
    values = prop.value[(Ellipsis, corners)]        # (C..., K+1, Q)
    q = index.shape[0]
    k = corners.shape[0] - 1
    if order == 0:
        # A piecewise-constant field steps between its regions and is flat
        # within them, so its gradient is zero wherever it is defined at all.
        return zeros(values.shape[:-2] + (geom.dim, q))
    ends = asarray(geom.coords)[:, corners]         # (D, K+1, Q)
    jac = ends[:, :k, :] - ends[:, k:k + 1, :]      # (D, K, Q)
    # The channels come from the property's values rather than from the fit,
    # because the two kinds of fit disagree about whether a channel axis is
    # present at all when there is only one: the monomial fit keeps it and the
    # Bezier fits drop it. The values are the authority.
    channels = values.shape[:-2]
    if order >= 2:
        if method not in DIFFERENTIABLE:
            raise NotImplementedError(
                f"the gradient of a {method!r} fit is not implemented yet;"
                f" {' and '.join(map(repr, DIFFERENTIABLE))} are")
        fit = _element_fit(geom, method)
        fitted = _fitted_gradient(geom, prop, order, gradient, name)
        du = im.reshape(
            fit(geom, loc, values, corners, fitted, order,
                whole=prop.value, derivative=True),
            (k,) + channels + (q,))                    # (K, C..., Q)
        # grad_x = J^+T grad_u, the pseudo-inverse per position: an element may
        # span fewer directions than the space it sits in, and a gradient across
        # that space has no component the field could have meant.
        jp = linalg.pinv(jac.transpose(2, 0, 1))        # (Q, K, D)
        return im.einsum('qkd,k...q->...dq', jp, du)
    # A linear field is its corners' values at their barycentric weights, so its
    # local gradient is the corner differences --- and the weights are affine in
    # the position, so one pseudo-inverse carries that into the global axes.
    du = values[..., :k, :] - values[..., k:k + 1, :]   # (C..., K, Q)
    jp = linalg.pinv(jac.transpose(2, 0, 1))            # (Q, K, D)
    return im.reshape(im.einsum('qkd,...kq->...dq', jp, du),
                      channels + (geom.dim, q))


def interpolate_hessian(geom, prop, at, /, interp=UNSET, gradient=UNSET,
                        name=None):
    '''Reads the hessian of a property's interpolated field at positions.

    The hessian is of the same field `interpolate` returns, and is zero below
    the quadratic order: a linear field's second derivative vanishes and a
    piecewise-constant one has none at all. Only a simplex geometry is answered,
    for the reason `interpolate_gradient` gives.

    Parameters
    ----------
    geom : SimplexGeometry
        The geometry the property belongs to.
    prop : Property
        The property to read.
    at : object
        Local coordinates, or a ``(D, Q)`` matrix of global positions.
    interp : str, int, tuple, None, or Ellipsis, optional
        The interpolation, overriding the property's own.
    gradient : array-like, None, or Ellipsis, optional
        The gradient the fit should use, overriding any the property carries.
    name : hashable or None, optional
        The property's name, which only a prism has any use for.

    Returns
    -------
    hessian : numpy.ndarray
        Shaped ``(C..., D, D, Q)``: the property's channel dimensions, the two
        derivative axes, and one hessian per position.
    '''
    if not isinstance(geom, SimplexGeometry):
        raise NotImplementedError(
            f"a {type(geom).__name__} has no element-wise derivative: its"
            f" interpolation is not a fit on an element, so there is no"
            f" polynomial to differentiate")
    (method, order) = prop.interp if interp is UNSET else normalize_interp(
        interp, prop.vartype)
    if geom.order == 0:
        (method, order) = ('nearest', 0)
    supported = supported_interp(geom.topo)
    if (method, order) not in supported:
        raise NotImplementedError(
            f"the interpolation ({method!r}, {order}) is not implemented for"
            f" this geometry; it supports {' and '.join(map(str, supported))}")
    (loc, _outside) = to_loc(geom, at)
    return _hessian_simplex(geom, prop, loc, method, order, gradient, name)


def _hessian_simplex(geom, prop, loc, method, order, gradient, name, /):
    '''The hessian of a simplex geometry's interpolated field.'''
    index = asarray(loc.index)
    corners = geom.topo.indices[:, index]           # (K+1, Q)
    values = prop.value[(Ellipsis, corners)]        # (C..., K+1, Q)
    q = index.shape[0]
    k = corners.shape[0] - 1
    dim = geom.dim
    if order < 2:
        # A linear field has no second derivative and a piecewise-constant one
        # has no derivative at all.
        return zeros(values.shape[:-2] + (dim, dim, q))
    if method not in HESSIAN_DIFFERENTIABLE:
        raise NotImplementedError(
            f"the hessian of a {method!r} fit is not implemented yet;"
            f" {' and '.join(map(repr, HESSIAN_DIFFERENTIABLE))} are")
    fit = _element_fit(geom, method)
    fitted = _fitted_gradient(geom, prop, order, gradient, name)
    hu = fit(geom, loc, values, corners, fitted, order,
             whole=prop.value, derivative=2)            # (K, K, C..., Q)
    ends = asarray(geom.coords)[:, corners]             # (D, K+1, Q)
    jac = ends[:, :k, :] - ends[:, k:k + 1, :]          # (D, K, Q)
    jp = linalg.pinv(jac.transpose(2, 0, 1))            # (Q, K, D)
    # H_x = J^+T H_u J^+, with no second-derivative term of its own because the
    # map from a position to a local coordinate is affine. The channels are
    # flattened so that the contraction is written with explicit labels --- an
    # einsum takes the ellipsis in one place, and this needs three operands.
    # The channels come from the property's values rather than from the fit,
    # because the two kinds of fit disagree about whether a channel axis is
    # present at all when there is only one: the monomial fit keeps it and the
    # Bezier fits drop it. The values are the authority.
    channels = values.shape[:-2]
    flat = im.reshape(hu, (k, k, -1, q))            # (K, K, C, Q)
    # Two contractions rather than one, so that the channel dimensions lead the
    # result as they lead a value or a gradient.
    step = im.einsum('qai,abnq->nibq', jp, flat)
    out = im.einsum('nibq,qbj->nijq', step, jp)
    return im.reshape(out, channels + (dim, dim, q))


def _reads_through_a_stack(geom, name, /):
    '''Whether a property of this geometry is read through a layer stack.

    True for a prism mesh whose property names a *vector* of elevations --- more
    layers than the geometry's two surfaces. A property whose elevations are a
    matrix is per position, so it has no single stack; one with a scalar
    elevation has nothing to blend between, and the surface methods answer it.
    '''
    elevations = getattr(geom, 'elevations', None)
    if elevations is None or not hasattr(geom, 'tetlayer'):
        return False
    if name is None:
        return False
    named = elevations.get(name, None)
    if named is None:
        return False
    return asarray(named).ndim == 1 and asarray(named).size > 1


def _substitute_null(res, missed, null, units, /):
    '''Replaces the marked positions of a result with a null value.

    The result's channel dimensions are leading, so the mask is broadcast
    across them. The result is in magnitudes and ``units`` are the property's
    units, which the null value is converted into and then reduced to its
    magnitude as well.
    '''
    # Copied through immlib rather than with numpy's `copy`, which a tensor does
    # not have --- and copied rather than viewed, because the array being marked
    # is the fit's or the kernel's own and must not be mutated under it. An add
    # of zero is a copy in either backend, and keeps whatever graph the array
    # came with.
    res = im.add(im.mag(res), 0)
    if null is None:
        fill = 0
    else:
        fill = null
        null_units = getattr(null, 'units', None)
        if null_units is not None:
            if units is not None and str(null_units) != str(units):
                fill = _in_units(im.mag(fill), null_units, units)
            else:
                fill = im.mag(fill)
    res[(Ellipsis, missed)] = fill
    return res


def _element_fit(geom, method, /):
    '''The fit that builds an element's field above linear.

    Which fit it is depends on the method and on the element. The *Bezier*
    method settles the freedom a quadratic or a cubic leaves by a construction
    that is the element's own: a segment's data determines its cubic exactly and
    leaves its quadratic one coefficient short, a triangle's leaves one control
    value, and a tetrahedron's leaves the four on its faces. The *polynomial*
    method fits the monomial basis instead, and that fit makes no use of how the
    corners are arranged, so one fit serves every kind of element.

    Parameters
    ----------
    geom : SimplexGeometry
        The geometry whose elements are being fitted.
    method : str
        The interpolation method: ``'bezier'``, ``'polynomial'``, or
        ``'clough-tocher'``.

    Returns
    -------
    callable
        The fit, called as ``fit(geom, loc, values, corners, gradient, order,
        whole=values)``. Every fit takes the last two arguments the same way and
        most of them ignore ``whole``: it is the property's values at *every*
        coordinate, which only a fit that reads the mesh's *edges* --- the
        Clough-Tocher element does --- has any use for, since a triangle's patch
        is built from its own corners and those corners need not be among the
        positions being asked about.

    Raises
    ------
    NotImplementedError
        If no quadratic or cubic fit is built for this method and element.
    '''
    if method == 'polynomial':
        return polynomial_fit
    if method == 'bezier':
        if isinstance(geom, SegPath):
            return segment_fit
        if isinstance(geom, TriMesh):
            return triangle_fit
        if isinstance(geom, TetMesh):
            return tetrahedron_fit
    if method == 'catmull-rom' and isinstance(geom, SegPath):
        # A path is the element this rule is stated on; a grid has its own
        # cardinal kernel, which agrees with this one sample for sample.
        return catmull_rom_fit
    if method == 'clough-tocher' and isinstance(geom, TriMesh):
        # A triangle is the element this scheme splits; there is no segmented
        # or tetrahedral form of it.
        return clough_tocher_fit
    if method == 'powell-sabin' and isinstance(geom, TriMesh):
        return powell_sabin_fit
    raise NotImplementedError(
        f"no quadratic or cubic fit is built for {method!r} on"
        f" {type(geom).__name__}")


def _interp_simplex(geom, prop, loc, method, order, gradient=None, /):
    '''Interpolates a simplex geometry's property at local coordinates.

    Parameters
    ----------
    geom : SimplexGeometry
        The geometry the property belongs to.
    prop : Property
        The property being read.
    loc : LocMixin
        The local coordinates to read it at.
    method : str
        The interpolation method, which chooses the fit above linear.
    order : int
        The order of the interpolation being asked for.
    gradient : array-like or None, optional
        The gradient to fit through, when one is needed and one was found. The
        default, ``None``, means the fit has none to use.

    Returns
    -------
    res : numpy.ndarray
        The values, with the property's channel dimensions and one value per
        position.
    corners : numpy.ndarray
        The ``(K+1, Q)`` matrix of the corners each position draws on.
    drawn : numpy.ndarray
        A ``(K+1, Q)`` boolean array marking the corners whose values the
        result draws on.
    '''
    index = asarray(loc.index)
    corners = geom.topo.indices[:, index]              # (K+1, Q)
    # Handed back as it is rather than converted, exactly as on a grid: a
    # property's values may be a tensor, and converting would fail for one that
    # requires a gradient and throw away the backend the fits must follow.
    values = prop.value[(Ellipsis, corners)]          # (C..., K+1, Q)
    q = index.shape[0]
    cols = arange(q)
    if geom.order == 0:
        # A point has neither interior nor weights, so a local coordinate is
        # just a point index and that point's value is the whole answer.
        return (values[..., 0, :], corners, ones(corners.shape, dtype=bool))
    if order >= 2:
        # The higher orders are built one element at a time.
        fit = _element_fit(geom, method)
        return (fit(geom, loc, values, corners, gradient, order,
                    whole=prop.value),
                corners, ones(corners.shape, dtype=bool))
    # The weights are handed back as they are, like the values: they are built
    # from the *positions*, so a tensor position makes them tensors, and the
    # gradient with respect to the position is their derivative.
    weight = loc.weight
    # A local coordinate stores the first K barycentric weights; the last
    # corner's weight is what they leave of the unit sum.
    full = im.concatenate([weight, im.reshape(
        im.subtract(1.0, im.sum(weight, axis=0)), (1, -1))], axis=0)
    if order == 0:
        best = full.argmax(axis=0)
        res = values[(Ellipsis, best, cols)]
        drawn = zeros(full.shape, dtype=bool)
        drawn[best, cols] = True
    else:
        # full is (K+1, Q), so it broadcasts against the values' trailing two
        # dimensions however many channel dimensions precede them. A corner
        # whose weight is zero must not contribute, or a missing value there
        # would poison the result through 0 * nan. The zero branch must be a
        # zero built from the values' own shape rather than the values scaled
        # by zero, which would remain nan where a value is missing.
        # Through immlib, so a tensor of values mixed with numpy weights is
        # promoted rather than reaching numpy's reflected operator, and the zero
        # it is guarded against is one in the values' own backend.
        drawn = im.greater(full, 0)
        res = im.mag(im.sum(im.where(drawn, im.multiply(values, full),
                                     im.zeros_like(values)), axis=-2))
    return (res, corners, drawn)


def segment_fit(geom, loc, values, corners, gradient, order, /, *,
                whole=None, derivative=False):
    '''Fits a Bezier polynomial of the given order through one segment's data.

    A segment's polynomial has more coefficients than its two endpoints have
    values, so the values alone cannot determine it: the slopes at the ends are
    what settles the rest. The values are *interpolated* --- the fit passes
    through them, which is what keeps the field continuous where two segments
    meet, as linear interpolation already is --- and the slopes fill in whatever
    freedom is left.

    At order 3 that freedom is exactly filled: a cubic has four coefficients and
    value and slope at each end are four conditions, so the fit is the classical
    cubic Hermite and there is nothing to choose. At order 2 the cubic's four
    conditions over-determine a quadratic's three coefficients, and the
    remaining one is settled by least squares over the two slopes. Writing the
    quadratic as a straight line plus a bump that vanishes at both ends,

        ``p(s) = v0 + (v1 - v0) s + c s (1 - s)``,

    makes the values exact whatever ``c`` is, and the least-squares answer is
    ``c = (a - b) / 2``: the slopes it achieves are the requested ones split
    evenly about the segment's own average slope.

    Parameters
    ----------
    geom : SimplexGeometry
        The geometry the segment belongs to.
    loc : LocMixin
        The local coordinates: a segment index and the weight of its first
        corner, which is 1 at that corner and 0 at the other.
    values : numpy.ndarray
        A ``(C..., 2, Q)`` array of the two corners' values at each position.
    corners : numpy.ndarray
        The ``(2, Q)`` matrix of the corners each position draws on.
    gradient : array-like
        A ``(C..., D, N)`` gradient over the geometry's coordinates.
    order : int
        ``2`` or ``3``.

    Returns
    -------
    numpy.ndarray
        The fitted values, with the property's channel dimensions and one value
        per position.
    '''
    # The geometry's coordinates and the gradient are handed back as they are:
    # either may be a tensor, and the whole point of the pass is that they reach
    # the arithmetic rather than being converted at the entrance. The arithmetic
    # below is immlib's, because a tensor of values mixed with a numpy coordinate
    # --- or the reverse --- would otherwise reach numpy's reflected operator,
    # which converts the tensor and raises.
    coords = geom.coords
    d = coords.shape[0]
    if gradient.shape[-2] != d:
        raise ValueError(
            f"the gradient has {gradient.shape[-2]} dimensions, but this"
            f" geometry occupies {d} of them")
    # The slope each corner asks for is the gradient's component along the
    # segment, scaled by the segment's length, because the fit's parameter runs
    # from 0 to 1 along the segment rather than over its length.
    ends = coords[:, corners]                          # (D, 2, Q)
    step = im.subtract(ends[:, 1, :], ends[:, 0, :])   # (D, Q)
    length = im.sqrt(im.sum(im.multiply(step, step), axis=0))     # (Q,)
    unit = im.divide(step, im.where(im.greater(length, 0), length, 1.0))
    # The gradient at each corner, projected onto the segment's direction.
    slopes = im.multiply(
        im.sum(im.multiply(gradient[(Ellipsis, corners)],   # (C..., D, 2, Q)
                           unit[:, None, :]), axis=-3), length[None, :])
    s = im.subtract(1.0, loc.weight[0])                # (Q,) from corner 0 to 1
    (v0, v1) = (values[..., 0, :], values[..., 1, :])
    (a, b) = (slopes[..., 0, :], slopes[..., 1, :])
    if order == 2:
        if derivative == 2:
            # The second derivative with respect to the parameter; the
            # parameter's reversal contributes (-1)^2, which is 1.
            return im.stack([im.stack([im.multiply(
                -1.0, im.subtract(a, b))])])
        if derivative:
            # The derivative with respect to the parameter, and the parameter
            # runs the other way: the local coordinate is the weight at corner 1,
            # so a step along the element is a step against `s`.
            return im.stack([im.multiply(-1.0, im.add(
                im.subtract(v1, v0), im.multiply(
                    im.divide(im.subtract(a, b), 2.0),
                    im.subtract(1.0, im.multiply(2.0, s)))))])
        return im.mag(im.add(im.add(v0, im.multiply(
            im.subtract(v1, v0), s)), im.multiply(
                im.divide(im.subtract(a, b), 2.0),
                im.multiply(s, im.subtract(1.0, s)))))
    basis = _hermite_basis(s, derivative)
    terms = (v0, a, v1, b)
    if derivative == 1:
        # The parameter runs opposite to the local weight, so the first
        # derivative is negated.
        return im.stack([im.multiply(-1.0, _hermite(basis, terms))])
    if derivative == 2:
        return im.stack([im.stack([_hermite(basis, terms)])])
    return im.mag(_hermite(basis, terms))


def monomial_exponents(dim, order, /):
    '''Returns the exponent of every monomial in ``dim`` variables to ``order``.

    The exponents are ordered by the size of the first variable's exponent, so
    the constant monomial comes first and the linear ones --- which are the
    gradient --- come next, before the terms of higher degree.

    Parameters
    ----------
    dim : int
        The number of variables, which for a geometry is the number of
        dimensions it occupies.
    order : int
        The greatest total degree to include.

    Returns
    -------
    list of tuple of int
        One exponent tuple per monomial, of length ``dim``, each summing to at
        most ``order``.
    '''
    if dim == 1:
        return [(power,) for power in range(order + 1)]
    res = []
    for power in range(order + 1):
        for tail in monomial_exponents(dim - 1, order - power):
            res.append((power,) + tail)
    return res


def _neighbours(edges, count, /):
    '''Returns each coordinate's neighbours in a geometry's edge matrix.'''
    res = [set() for _ in range(count)]
    for (a, b) in zip(edges[0], edges[1]):
        (a, b) = (int(a), int(b))
        if a != b:
            res[a].add(b)
            res[b].add(a)
    return res


def _stencil(neighbours, node, wanted, /):
    '''Returns the nodes within a growing graph distance of one node.

    The distance grows until the stencil holds ``wanted`` nodes or the geometry
    runs out of them, so that a node with few neighbours is estimated from a
    wider set than its immediate ring rather than from too little data.

    Parameters
    ----------
    neighbours : sequence of set
        One set of neighbours per node.
    node : int
        The node whose stencil is wanted.
    wanted : int
        How many nodes the stencil should hold if the geometry has them.

    Returns
    -------
    list of int
        The stencil's nodes, sorted, so that the fit through them is the same
        every time.
    '''
    seen = {node}
    frontier = [node]
    while len(seen) < wanted and frontier:
        following = []
        for j in frontier:
            for k in neighbours[j]:
                if k not in seen:
                    seen.add(k)
                    following.append(k)
        frontier = following
    return sorted(seen)


def simplex_exponents(order, parts=3, /):
    '''Returns the multi-indices of a Bezier simplex's control values.

    A polynomial of degree ``order`` on a simplex is a combination of the
    Bernstein basis polynomials, one per multi-index whose entries sum to the
    order. Those with a single non-zero entry sit at the corners, those with two
    along the edges, and the rest further in: on a triangle only ``(1, 1, 1)``,
    and on a tetrahedron the four that have two non-zero entries, one on each
    face. The order in which they come back is by the first entry, then the
    second, and so on.

    Parameters
    ----------
    order : int
        The degree.
    parts : int, optional
        How many corners the simplex has, which is one more than its dimension:
        3 for a triangle, the default, and 4 for a tetrahedron.

    Returns
    -------
    list of tuple of int
        One index tuple per control value.
    '''
    if parts == 1:
        return [(order,)]
    res = []
    for i in range(order + 1):
        for tail in simplex_exponents(order - i, parts - 1):
            res.append((i,) + tail)
    return res


def _corner_controls(control, powers, order, values, parts, /):
    '''Fills a Bezier control array's corner entries from the corner values.'''
    for c in range(parts):
        corner = tuple(order if i == c else 0 for i in range(parts))
        control[powers.index(corner)] = values[..., c, :]


def _edge_controls(control, powers, order, values, at, ends, edges, parts, /):
    '''Fills a Bezier control array's edge entries from the gradients.'''
    for (i, j) in edges:
        step = ends[:, j, :] - ends[:, i, :]
        # The slope each end asks for along the edge is the gradient's component
        # in the edge's direction.
        at_i = im.sum(im.multiply(at[..., :, i, :], step), axis=-2)
        at_j = im.sum(im.multiply(at[..., :, j, :], step), axis=-2)
        near_i = tuple(order - 1 if c == i else (1 if c == j else 0)
                       for c in range(parts))
        if order == 3:
            control[powers.index(near_i)] = im.mag(im.add(
                values[..., i, :], im.divide(at_i, 3.0)))
            near_j = tuple(1 if c == i else (order - 1 if c == j else 0)
                           for c in range(parts))
            control[powers.index(near_j)] = im.mag(im.subtract(
                values[..., j, :], im.divide(at_j, 3.0)))
        else:
            # A quadratic's middle control is the reflection of the midpoint's
            # value about the endpoints' average, not the midpoint itself.
            control[powers.index(near_i)] = im.mag(im.add(
                im.divide(im.add(values[..., i, :], values[..., j, :]), 2.0),
                im.divide(im.subtract(at_i, at_j), 4.0)))


def _bernstein_fit(control, weight, powers, order, derivative, /):
    '''Evaluates a Bezier control array at a point's barycentric weights.'''
    exponents = asarray(powers)
    # The last weight is what the first ones leave of the unit sum.
    full = im.concatenate([weight, im.reshape(
        im.subtract(1.0, im.sum(weight, axis=0)), (1, -1))], axis=0)
    basis = (full.T[None, :, :] ** exponents[:, None, :]).prod(axis=-1)
    counts = asarray([factorial(p) for p in exponents.ravel()]
                     ).reshape(exponents.shape).prod(axis=1)
    if derivative:
        d = _bernstein_gradient(full, exponents, counts, order,
                                exponents.shape[1] - 1, derivative)
        if derivative == 1:
            return im.einsum('kwq,w...q->k...q', d, control)
        return im.stack([im.einsum('kwq,w...q->k...q', one, control)
                         for one in d])
    basis = basis * (factorial(order) / counts)[:, None]
    return im.mag(im.einsum('wq,w...q->...q', basis, control))


def triangle_fit(geom, loc, values, corners, gradient, order, /, *,
                 whole=None, derivative=False):
    '''Fits a Bezier polynomial of the given order through one triangle's data.

    A triangle's polynomial is determined by its values and its corners'
    gradients --- except for one degree of freedom, because a cubic has ten
    coefficients where a triangle's three values and three gradients give nine
    conditions, and a quadratic has six where they give more than enough. The
    construction that settles the rest is the Bezier one, edge by edge:

    * Each edge carries a one-dimensional fit of its own, through the values and
      the slopes at *its* two corners, exactly as a segment's fit is made. Two
      triangles sharing an edge therefore give that edge the same polynomial,
      which is what keeps the field continuous across it, and it is why the
      construction starts with the edges rather than the triangle. Its middle
      control value is the *reflection* of the edge's midpoint value about the
      endpoints' average: a quadratic's middle control is not the value at the
      midpoint, and using that value instead costs the fit its reproduction.
    * A cubic has one control value left inside, and it is the average of the
      three edges' *degree-2* control values --- the reflected midpoints below,
      not the cubic edges' midpoint values. Degree elevation of a quadratic
      gives exactly that average, so the rule is what reproduces quadratics
      exactly, which is the most the corners can determine: a general cubic's
      interior value is not knowable from them, which is why the C1 schemes
      split the triangle instead of fitting it whole.

    Parameters
    ----------
    geom : SimplexGeometry
        The geometry the triangle belongs to.
    loc : LocMixin
        The local coordinates: a triangle index and the first two barycentric
        weights.
    values : numpy.ndarray
        A ``(C..., 3, Q)`` array of the corners' values at each position.
    corners : numpy.ndarray
        The ``(3, Q)`` matrix of the corners each position draws on.
    gradient : array-like
        A ``(C..., D, N)`` gradient over the geometry's coordinates.
    order : int
        ``2`` or ``3``.

    Returns
    -------
    numpy.ndarray
        The fitted values, with the property's channel dimensions and one value
        per position.
    '''
    coords = geom.coords
    dim = coords.shape[0]
    if gradient.shape[-2] != dim:
        raise ValueError(
            f"the gradient has {gradient.shape[-2]} dimensions, but this"
            f" geometry occupies {dim} of them")
    powers = simplex_exponents(order)
    q = corners.shape[1]
    ends = coords[:, corners]                                  # (D, 3, Q)
    # The gradient at each of the corners, which is also how the channels are
    # carried: a scalar property's gradient is (D, N) and a channelled one's is
    # (C..., D, N), and the corner axis is the last either way.
    at = gradient[..., :, corners]                             # (C..., D, 3, Q)
    # The control values are held in the backend of the values, the gradient and
    # the coordinates promoted together. All three reach this array: the corners
    # and the edge fits from the values and the gradient, and the step each edge
    # fit is taken along from the corners. And the promotion has to happen to
    # *all three* rather than to the array alone, because the assignment refuses
    # in both directions --- a tensor will not go into an array made as numpy,
    # and a numpy value will not go into a tensor.
    (values, gradient, _) = im.promote(values, gradient, geom.coords)
    control = _bspline._zeros_for(
        values, (len(powers),) + tuple(values.shape[:-2]) + (q,))
    # The corners hold their own values, and each edge holds the
    # one-dimensional fit of its two ends.
    _corner_controls(control, powers, order, values, 3)
    _edge_controls(control, powers, order, values, at, ends,
                   ((0, 1), (1, 2), (2, 0)), 3)
    if order == 3:
        # The one interior control value: the average of the three edges'
        # *degree-2* control values, which is what degree elevation asks for.
        # Taking the average of the cubic edges' midpoint values instead --- the
        # same tempting mistake as above --- is what stops a naive cubic patch
        # reproducing quadratics.
        middle = []
        for (i, j) in ((0, 1), (1, 2), (2, 0)):
            near_i = tuple(order - 1 if c == i else (1 if c == j else 0)
                           for c in range(3))
            near_j = tuple(1 if c == i else (order - 1 if c == j else 0)
                           for c in range(3))
            at_i = tuple(order if c == i else 0 for c in range(3))
            at_j = tuple(order if c == j else 0 for c in range(3))
            # The cubic edge's own value at its midpoint ...
            halfway = (control[powers.index(at_i)]
                       + 3.0 * control[powers.index(near_i)]
                       + 3.0 * control[powers.index(near_j)]
                       + control[powers.index(at_j)]) / 8.0
            # ... reflected, as a control value of degree 2 must be.
            middle.append(2.0 * halfway
                          - (values[..., i, :] + values[..., j, :]) / 2.0)
        control[powers.index((1, 1, 1))] = im.mag(
            im.divide(sum(middle), 3.0))
    return _bernstein_fit(control, loc.weight, powers, order, derivative)


def tetrahedron_fit(geom, loc, values, corners, gradient, order, /, *,
                    whole=None, derivative=False):
    '''Fits a Bezier polynomial of the given order through one tetrahedron's
    data.

    A tetrahedron's polynomial is determined by its values and its corners'
    gradients except for four degrees of freedom, because a cubic has twenty
    control values where four values and four gradients give sixteen conditions,
    and a quadratic has ten where they give more than enough. The construction
    that settles the rest is the triangle's, applied to each of the four faces:

    * Each edge carries the one-dimensional fit of its own two ends, exactly as a
      segment's fit is made and as a triangle's edges are. Two tetrahedra
      sharing a face give each of that face's edges the same polynomial, which is
      what keeps the field continuous across it, and it is why the construction
      starts with the edges. Its middle control value is the *reflection* of the
      edge's midpoint value about the endpoints' average: a quadratic's middle
      control is not the value at the midpoint, and using that value instead
      costs the fit its reproduction.
    * A cubic has one control value left on each face, and each is the average of
      that face's three edges' *degree-2* control values --- the reflected
      midpoints, not the cubic edges' midpoint values. Degree elevation of a
      quadratic gives exactly those averages, so the rule is what reproduces
      quadratics exactly, which is the most the corners can determine: a general
      cubic's face values are not knowable from them.

    Nothing settles a value *inside* the tetrahedron, because a cubic has none
    there; the first that does is a quartic's, at ``(1, 1, 1, 1)``.

    Parameters
    ----------
    geom : SimplexGeometry
        The geometry the tetrahedron belongs to.
    loc : LocMixin
        The local coordinates: a tetrahedron index and the first three
        barycentric weights.
    values : numpy.ndarray
        A ``(C..., 4, Q)`` array of the corners' values at each position.
    corners : numpy.ndarray
        The ``(4, Q)`` matrix of the corners each position draws on.
    gradient : array-like
        A ``(C..., D, N)`` gradient over the geometry's coordinates.
    order : int
        The order of the fit, ``2`` or ``3``.

    Returns
    -------
    numpy.ndarray
        The fitted values, with the property's channel dimensions and one value
        per position.
    '''
    coords = geom.coords
    dim = coords.shape[0]
    if gradient.shape[-2] != dim:
        raise ValueError(
            f"the gradient has {gradient.shape[-2]} dimensions, but this"
            f" geometry occupies {dim} of them")
    powers = simplex_exponents(order, 4)
    q = corners.shape[1]
    ends = coords[:, corners]                                  # (D, 4, Q)
    # The gradient at each of the corners, which is also how the channels are
    # carried: a scalar property's gradient is (D, N) and a channelled one's is
    # (C..., D, N), and the corner axis is the last either way.
    at = gradient[..., :, corners]                             # (C..., D, 4, Q)
    # The control values are held in the backend of the values, the gradient and
    # the coordinates promoted together. All three reach this array: the corners
    # and the edge fits from the values and the gradient, and the step each edge
    # fit is taken along from the corners. And the promotion has to happen to
    # *all three* rather than to the array alone, because the assignment refuses
    # in both directions --- a tensor will not go into an array made as numpy,
    # and a numpy value will not go into a tensor.
    (values, gradient, _) = im.promote(values, gradient, geom.coords)
    control = _bspline._zeros_for(
        values, (len(powers),) + tuple(values.shape[:-2]) + (q,))
    # The corners hold their own values, and each edge holds the
    # one-dimensional fit of its two ends.
    _corner_controls(control, powers, order, values, 4)
    _edge_controls(control, powers, order, values, at, ends,
                   combinations(range(4), 2), 4)
    if order == 3:
        # One control value per face, each the average of that face's own three
        # edges' *degree-2* control values, which is what degree elevation asks
        # for. It is the triangle's rule, and it uses only the three corners of
        # the face, so the two tetrahedra that share the face agree on it.
        for face in combinations(range(4), 3):
            middle = []
            for (i, j) in ((face[0], face[1]), (face[1], face[2]),
                           (face[2], face[0])):
                near_i = tuple(order - 1 if c == i else (1 if c == j else 0)
                               for c in range(4))
                near_j = tuple(1 if c == i else (order - 1 if c == j else 0)
                               for c in range(4))
                at_i = tuple(order if c == i else 0 for c in range(4))
                at_j = tuple(order if c == j else 0 for c in range(4))
                # The cubic edge's own value at its midpoint ...
                halfway = (control[powers.index(at_i)]
                           + 3.0 * control[powers.index(near_i)]
                           + 3.0 * control[powers.index(near_j)]
                           + control[powers.index(at_j)]) / 8.0
                # ... reflected, as a control value of degree 2 must be.
                middle.append(
                    2.0 * halfway
                    - (values[..., i, :] + values[..., j, :]) / 2.0)
            inside = tuple(1 if c in face else 0 for c in range(4))
            control[powers.index(inside)] = im.mag(
                im.divide(sum(middle), 3.0))
    return _bernstein_fit(control, loc.weight, powers, order, derivative)


def _bernstein_gradient(full, exponents, counts, order, k, count=1, /):
    '''The derivatives of the Bernstein basis along an element's own axes.

    A local coordinate is the first ``K`` barycentric weights, the last being
    what they leave of the unit sum, so a derivative along one of them is the
    difference of two barycentric derivatives, ``d/du_a = d/dL_a - d/dL_K`` ---
    and a second derivative is that difference applied twice, which is four
    barycentric derivatives with alternating signs.

    Parameters
    ----------
    full : array-like
        The ``(K+1, Q)`` barycentric weights, the last being the remainder.
    exponents : numpy.ndarray
        The ``(W, K+1)`` exponents of the control points.
    counts : numpy.ndarray
        The ``(W,)`` products of the factorials of the exponents.
    order : int
        The fit's order, which is the total degree of every control point.
    k : int
        The number of the element's own axes.
    count : int, optional
        ``1`` for the gradient, ``2`` for the hessian.

    Returns
    -------
    gradient : numpy.ndarray
        A ``(K, W, Q)`` array for the gradient --- the derivative of each
        control point's basis along each of the element's own axes, at each
        position --- or a ``(K, K, W, Q)`` array for the hessian.
    '''
    scale = (factorial(order) / counts)[:, None]

    def bary(axes, /):
        '''The basis differentiated along a multiset of barycentric axes.'''
        d = ones((len(exponents), full.shape[1]))
        for i in range(exponents.shape[1]):
            e = exponents[:, i]
            for axis in axes:
                if i == axis:
                    # Clamped before the power so that none is taken negative;
                    # the multiplication by the exponent below zeroes the terms
                    # whose exponent was too small anyway.
                    e = (e - 1).clip(min=0)
            d = im.multiply(d, im.pow(full[i][None, :], e[:, None]))
        # The exponent's own factor, once per axis named: e, and e - 1 more
        # when it is named twice, which is what makes the diagonal the second
        # derivative rather than the square of the first.
        for axis in sorted(set(axes)):
            e = exponents[:, axis]
            d = im.multiply(d, e[:, None])
            if axes.count(axis) == 2:
                d = im.multiply(d, (e - 1).clip(min=0)[:, None])
        return im.multiply(d, scale)

    if count == 1:
        return im.stack([im.add(bary((axis,)),
                                im.multiply(bary((k,)), -1.0))
                         for axis in range(k)])
    out = []
    for a in range(k):
        row = []
        for b in range(k):
            t = bary((a, b))
            t = im.add(t, im.multiply(bary((a, k)), -1.0))
            t = im.add(t, im.multiply(bary((k, b)), -1.0))
            t = im.add(t, bary((k, k)))
            row.append(t)
        out.append(im.stack(row))
    return im.stack(out)


def _monomials(powers, u, /):
    '''The monomials of a list of exponent tuples at one position.'''
    res = []
    for power in powers:
        value = 1.0
        for (entry, weight) in zip(power, u):
            value *= weight ** entry
        res.append(value)
    return res


def _monomial_gradients(powers, u, axis, /):
    '''The derivatives of the monomials at one position, along one axis.'''
    res = []
    for power in powers:
        if power[axis] == 0:
            res.append(0.0)
            continue
        value = float(power[axis])
        for (i, (entry, weight)) in enumerate(zip(power, u)):
            value *= weight ** (entry - (1 if i == axis else 0))
        res.append(value)
    return res


def _local_design(powers, count, /):
    '''The design matrix of the monomial fit on one element of a kind.

    Each corner contributes one **value** condition and one **gradient**
    condition per local axis, and the columns are the monomials. The corners'
    local coordinates are the same for every element of a kind --- a corner is
    at a unit vector of the local coordinates, and the last corner is at their
    origin, because its weight is the one the others leave --- so the matrix is
    built once and used for every element.

    Parameters
    ----------
    powers : list of tuple of int
        The exponents of the monomials, as ``monomial_exponents`` gives them.
    count : int
        The corners the elements have.

    Returns
    -------
    design : numpy.ndarray
        A ``(R, W)`` matrix of the monomials at each condition.
    conditions : list of tuple
        One entry per row: ``('value', corner)`` or ``('gradient', corner,
        axis)``, which says where the row's right-hand side comes from.
    '''
    k = count - 1
    rows = []
    conditions = []
    for c in range(count):
        # A corner's local coordinates: the unit vector naming it, and the
        # origin for the last, whose weight is what the others leave.
        u = [1.0 if i == c else 0.0 for i in range(k)]
        rows.append(_monomials(powers, u))
        conditions.append(('value', c))
        for axis in range(k):
            rows.append(_monomial_gradients(powers, u, axis))
            conditions.append(('gradient', c, axis))
    return (asarray(rows), conditions)


def polynomial_fit(geom, loc, values, corners, gradient, order, /, *,
                   whole=None, derivative=False):
    '''Fits a polynomial of the given order through elements' data by least
    squares, in the monomial basis.

    Unlike the Bezier fits, this one is the same for every kind of element,
    because it makes no use of how the corners are arranged: it writes a
    polynomial of the given degree in the element's own local coordinates ---
    the barycentric weights a local coordinate stores, which name a position
    within an element uniquely --- and finds its coefficients by least squares
    from the conditions the data supplies.

    Those conditions are the corners' values and the corners' gradients: one
    value and one gradient per corner, in the element's own coordinates, which
    is ``(K+1)(K+1)`` conditions against ``C(order+K, K)`` coefficients. Which
    of the two is the greater decides what the fit can promise, and the two
    cases alternate with the order and the element:

    ===================  ==========  ============  ==========================
    element              conditions  coefficients  what the fit gives back
    ===================  ==========  ============  ==========================
    segment, order 2     4           3             the data's own polynomial
    segment, order 3     4           4             the data's own polynomial
    triangle, order 2    9           6             the data's own polynomial
    triangle, order 3    9           10            the data, and least-norm
    tetrahedron, order 2 16          10            the data's own polynomial
    tetrahedron, order 3 16          20            the data, and least-norm
    ===================  ==========  ============  ==========================

    Where the conditions outnumber the coefficients, the data *is* the
    polynomial: a quadratic's values and gradients over-determine the fit, so
    the least-squares solution is that quadratic, and a field of that degree
    comes back exactly. Where the coefficients outnumber the conditions, the fit
    matches the data --- exactly, since there is room to --- and the freedom left
    over is settled by taking the solution of least norm, which is what a
    least-squares solver returns. That last part is a choice, and it is not the
    choice that reproduces quadratics: a cubic that agrees with a quadratic at
    the corners may differ from it between them, and the least-norm one does.
    The Bezier fits make the other choice, spending those degrees of freedom on
    the degree-elevation rule that recovers a quadratic exactly.

    **And what it does not promise.** The fit is over the data as it stands, so
    where the conditions outnumber the coefficients it does not interpolate the
    corners unless the data is consistent --- a value and a gradient at the same
    corner that a quadratic could not have produced are settled against one
    another rather than both honoured, and the field need not be continuous
    across a shared face. The Bezier fits hold the corners exactly whatever the
    data, which is what makes them continuous, at the cost of using the gradients
    in a fixed way rather than a least-squares one.

    Parameters
    ----------
    geom : SimplexGeometry
        The geometry the elements belong to.
    loc : LocMixin
        The local coordinates: an element index and the barycentric weights.
    values : numpy.ndarray
        A ``(C..., K+1, Q)`` array of the corners' values at each position.
    corners : numpy.ndarray
        The ``(K+1, Q)`` matrix of the corners each position draws on.
    gradient : array-like
        A ``(C..., D, N)`` gradient over the geometry's coordinates.
    order : int
        The order of the fit, ``2`` or ``3``.

    Returns
    -------
    numpy.ndarray
        The fitted values, with the property's channel dimensions and one value
        per position.
    '''
    # The geometry's coordinates and the gradient are handed back as they are,
    # as everywhere else: either may be a tensor, and the arithmetic below is the
    # backend's own.
    coords = geom.coords
    (dim, count) = (coords.shape[0], corners.shape[0])
    k = count - 1
    if gradient.shape[-2] != dim:
        raise ValueError(
            f"the gradient has {gradient.shape[-2]} dimensions, but this"
            f" geometry occupies {dim} of them")
    index = asarray(loc.index)
    weight = loc.weight
    channels = tuple(values.shape[:-2])
    width = 1
    for c in channels:
        width *= c
    powers = monomial_exponents(k, order)
    exponents = asarray(powers)
    (design, conditions) = _local_design(powers, count)
    inverse = linalg.pinv(design)                          # (W, R)
    # The element each position falls in, and where its data is read from: the
    # corners of an element do not depend on the position, so one position per
    # element is enough to read them all.
    (elements, back) = unique(index, return_inverse=True)
    if elements.size == 0:
        return _bspline._zeros_for(im.promote(values, weight)[0],
                                channels + (0,))
    (_, first) = unique(back, return_index=True)
    here = geom.topo.indices[:, elements]                  # (K+1, E)
    ends = coords[:, here]                                 # (D, K+1, E)
    data_values = values[(Ellipsis, slice(None), first)]   # (C..., K+1, E)
    data_gradient = gradient[(Ellipsis, slice(None), here)]  # (C..., D, K+1, E)
    # The gradient the data gives, written in the element's own coordinates. A
    # position is ``X_K + J u`` in those coordinates, where ``J`` has the
    # vectors from the last corner to the others as its columns, so the chain
    # rule says ``grad_u = J^T grad_x``; the inverse map is
    # ``grad_x = J^{+,T} grad_u`` with the pseudo-inverse. The transpose is also
    # a projection: the element spans K directions however many dimensions the
    # geometry has, and a gradient with a component across that space has no
    # component left after the multiply, which is the only part of it the field
    # could have meant.
    origin = ends[:, k, :]                                 # (D, E)
    jacobian = ends[:, :k, :] - origin[:, None, :]         # (D, K, E)
    local = im.einsum('dke,...dce->...kce', jacobian, data_gradient)
    # One row of the right-hand side per condition: the corner's value, or its
    # gradient along one of the element's own axes. The rows are stacked rather
    # than assigned into an array made beforehand, because the values may be a
    # tensor and an array allocated as numpy could not hold them.
    rows = []
    for condition in conditions:
        if condition[0] == 'value':
            rows.append(im.reshape(data_values[..., condition[1], :],
                                   (width, elements.size)))
        else:
            rows.append(im.reshape(local[..., condition[2], condition[1], :],
                                   (width, elements.size)))
    target = im.stack(rows)
    coefficients = im.einsum('wr,rce->wce', inverse, target)  # (W, C, E)
    # Evaluate at the positions, each one with its own element's polynomial.
    chosen = coefficients[(Ellipsis, back)]                # (W, C, Q)
    basis = ones((len(powers), weight.shape[1]))
    for axis in range(k):
        basis = im.multiply(basis, im.pow(
            weight[axis][None, :], exponents[:, axis][:, None]))
    if derivative:
        # The derivative of each monomial in the element's own coordinates: the
        # same product with one exponent lowered, and zero along an axis the
        # monomial does not use. The lowered exponent is clamped at zero so that
        # no power is ever taken negative --- the multiplication by the exponent
        # that follows zeroes those terms anyway.
        def once(axes):
            dbasis = ones((len(powers), weight.shape[1]))
            for i in range(k):
                e = exponents[:, i]
                for axis in axes:
                    if i == axis:
                        e = (e - 1).clip(min=0)
                dbasis = im.multiply(dbasis, im.pow(
                    weight[i][None, :], e[:, None]))
            # The exponent's own factor, once per axis *named* rather than once
            # per occurrence: `e` for a first derivative, and `e - 1` more when
            # the axis is named twice, which is what makes the diagonal the
            # second derivative rather than the square of the first.
            for axis in sorted(set(axes)):
                e = exponents[:, axis]
                dbasis = im.multiply(dbasis, e[:, None])
                if axes.count(axis) == 2:
                    # ...and one factor of e - 1 more, which is the difference
                    # between the second derivative and the square of the
                    # first.
                    dbasis = im.multiply(
                        dbasis, (e - 1).clip(min=0)[:, None])
            return im.einsum('wq,wcq->cq', dbasis, chosen)
        if derivative == 1:
            return im.stack([once((axis,)) for axis in range(k)])
        # The hessian, one (K, K) block per position: the same product with two
        # exponents lowered, the two being the same axis on the diagonal.
        return im.stack([im.stack([once((a, b)) for b in range(k)])
                         for a in range(k)])
    res = im.einsum('wq,wcq->cq', basis, chosen)
    return im.mag(im.reshape(res, channels + (weight.shape[1],)))


def clough_tocher_fit(geom, loc, values, corners, slopes, order, /, *,
                      whole=None, derivative=False):
    '''Fits a C1 piecewise cubic through one triangle's data.

    The element is the Clough-Tocher one: the triangle is split into three by
    joining its centroid to its corners, and each third carries a cubic Bezier
    patch. Its twelve numbers are the value and the gradient at each corner and
    the derivative across each edge at its midpoint, and they determine a
    piecewise cubic that is C1 across the edges the pieces share. The
    construction is in ``euclib.types._clough_tocher``, with the derivation on the method's
    documentation page.

    Three of the twelve numbers are per *edge* and a `Property` carries its data
    per coordinate, so they are estimated from the mesh --- see
    ``_clough_tocher.edge_data``, which averages what the triangles sharing an edge say the
    derivative is, and which makes them agree because a cross-derivative along
    an edge is a quadratic whose ends are pinned by the corner gradients.

    This is the *cubic* scheme, so it answers at order 3 and no other: a
    quadratic piecewise patch that is C1 across the same split is Powell-Sabin's
    method, which is a different construction.

    '''
    if order != 3:
        raise ValueError("the Clough–Tocher fit answers at order 3 only")
    coords = geom.coords
    dim = coords.shape[0]
    # A triangle in space is no different to construct on than one in a plane:
    # its three pieces are coplanar however it sits, its control net is the
    # four-point net the plane's is, and its interior conditions are the plane's.
    # What makes that true is where the twelve numbers *come from*. Two of the
    # three kinds are the corners' values and the slopes at each corner along
    # each of its edges --- and a slope is a derivative in a direction defined by
    # the geometry, so the number is the same one for the triangle in the plane
    # and the triangle in space. The third kind is the derivative across an edge,
    # whose direction is the edge turned a quarter turn *within the triangle's
    # plane*; that direction is a vector in space, the derivative along it is a
    # derivative of the same field, and the turn keeps two triangles sharing an
    # edge agreeing about which way it points. Nothing here ever needs a
    # coordinate component of a gradient, which is the one thing a triangle in
    # space would not have to offer.
    channels = tuple(values.shape[:-2])
    width = 1
    for entry in channels:
        width *= entry
    # An edge's derivative is what the two triangles holding it say, so the
    # estimate is made over the whole mesh and not only where the positions are:
    # a triangle's patch reads its own three corners plus the slopes on its
    # edges, and those corners need not be among the positions asked about.
    # Scattering the gathered values back would leave every other coordinate
    # zero, so the estimate would come from a field that is mostly nothing
    # rather than from the edges the fit reads.
    if whole is None:
        raise ValueError(
            "the Clough-Tocher fit needs the property's values at every"
            " coordinate, as `whole`; it reads the mesh's edges, which a"
            " triangle's own corners do not determine")
    # Which of the two the datum comes from is a question about the
    # *coordinates*: a scipy operator holds no graph, so a tensor's datum is
    # built from them on the call instead. See `edge_mean` in `_geom.py` for why
    # it cannot simply be cached with one.
    tensor_coords = getattr(geom.coords, 'requires_grad', False)
    if tensor_coords:
        (mean, edges, rows_of) = geom.interp_data['edge_mean']
    else:
        (operator, edges, rows_of) = geom.interp_data['edge_data']
    # The values and the slopes are handed back and combined through immlib: the
    # edge derivative is a fixed operator over the whole mesh, and its product
    # with the values is the one place a tensor has to reach a sparse matrix.
    stacked = im.reshape(im.concatenate(
        [im.reshape(whole, (width, coords.shape[1])),
         im.reshape(slopes, (width, dim * coords.shape[1]))], axis=-1),
        (width, coords.shape[1] + dim * coords.shape[1]))
    across = (_clough_tocher.edge_data_many(coords, asarray(geom.topo.indices),
                                 mean, stacked)                # (C, E)
              if tensor_coords else
              _operator_product(operator, stacked, width))
    indices = asarray(geom.topo.indices)
    index = asarray(loc.index)
    weight = loc.weight
    (elements, back) = unique(index, return_inverse=True)
    (_, first) = unique(back, return_index=True)
    # The values, the slopes and the geometry's *coordinates* promoted together
    # decide the backend of the arrays built below, since all three are assigned
    # into them: the values directly, and the slope along each edge from a
    # gradient and a direction that belongs to the geometry. Promoting them
    # together rather than the array alone is what makes the assignment work in
    # both directions --- a tensor will not go into an array made as numpy, and
    # a numpy value will not go into a tensor.
    # ``across`` too: it comes from the edge operator, which is a constant and
    # so is numpy where the rest may be tensors, and it is assigned into the
    # same array.
    (values, whole, slopes, across, _) = im.promote(
        values, whole, slopes, across, geom.coords)
    like = whole
    # The result may be a tensor even when the data are arrays, because the
    # *position* or the geometry's *coordinates* may be one: what is assigned
    # into it is built from the weights and from the element's basis, and a
    # numpy result could not hold a tensor. It is promoted apart from ``like``
    # for that reason --- the numbers the element reads hold the data, which are
    # arrays in this case, and promoting those too would refuse them.
    res = _bspline._zeros_for(
        im.promote(whole, slopes, weight, geom.coords)[0],
        channels + (index.shape[0],))
    if derivative:
        # Two axes for a gradient --- the element's own --- and four for a
        # hessian: two in and two out, in the channel order a value has.
        lead = (2,) if derivative == 1 else (2, 2)
        res_d = _bspline._zeros_for(
            im.promote(whole, slopes, weight, geom.coords)[0],
            lead + channels + (index.shape[0],))
    # One solve for every element these positions touch, rather than one per
    # element: the basis is a (53, 30) least-squares system whose *assembly*
    # costs six hundred pseudo-inverses, and a fit that touched five thousand
    # elements spent two and a half minutes in this. The batched build is the
    # same rows for the whole mesh at once --- see `_clough_tocher.basis_many`, which a test
    # holds to `_clough_tocher.basis` triangle by triangle.
    # Through immlib's permutation: `Tensor.transpose` takes two axes where
    # numpy's takes a permutation, so the numpy spelling is a trap on a
    # tensor's coordinates --- which is exactly the case this is for.
    bases = _clough_tocher.basis_many(
        im.mag(im.permute(coords[:, indices[:, elements]], (2, 0, 1))))
    for (slot, element) in enumerate(elements):
        here = indices[:, element]
        # The twelve numbers, in the order the element's rows are built: a
        # value and two gradient components for each corner in turn, and then
        # the derivative across each of its three edges.
        numbers = _bspline._zeros_for(like, (width, 12))
        for vertex in range(3):
            numbers[:, 3 * vertex] = im.mag(im.reshape(
                values[(Ellipsis, vertex, first[slot])], width))
            # The derivative at this corner *along each of its edges*, which is
            # a direction in the geometry and so is the same number whether the
            # triangle is in a plane or in space. A component of the gradient in
            # a coordinate direction is only this when the edge runs along that
            # axis.
            for (place, other) in enumerate(_clough_tocher.neighbours_of(vertex)):
                along = (coords[:, here[other]]
                         - coords[:, here[vertex]]).reshape(dim)
                numbers[:, 3 * vertex + 1 + place] = im.mag(im.reshape(
                    im.einsum('...d,d->...',
                              slopes[(Ellipsis, slice(None), here[vertex])],
                              along), width))
        for k in range(3):
            numbers[:, 9 + k] = across[:, rows_of[element, k]]
        # The twelve control vectors for this triangle's shape, and the
        # controls they give these numbers.
        controls = im.mag(im.matmul(numbers, bases[slot].T))
        rows = flatnonzero(back == slot)
        (pieces, inside) = _clough_tocher.sub_weights(weight[:, rows])
        for k in range(3):
            at = flatnonzero(pieces == k)
            if at.size == 0:
                continue
            if derivative:
                # The patch's gradient in the *piece's* free weights, then
                # through the map to the triangle's --- which `free_map` gives,
                # a step in the triangle's *j*th free weight moving the piece's
                # *i*th by its `[i, j]`.
                d = _clough_tocher.evaluate_gradient(controls[:, k * 10:(k + 1) * 10],
                                          inside[at].T)      # (2, C..., n)
                free = _clough_tocher.free_map(k)
                flat = im.reshape(d, (2, -1, at.size))
                if derivative == 1:
                    res_d[(Ellipsis, rows[at])] = im.mag(im.reshape(
                        im.einsum('ij,icq->jcq', free, flat),
                        (2,) + channels + (at.size,)))
                else:
                    # The congruence `free^T H free`, the map from a position
                    # to a local coordinate being affine.
                    h = im.reshape(
                        _clough_tocher.evaluate_hessian(controls[:, k * 10:(k + 1) * 10],
                                             inside[at].T),
                        (2, 2, -1, at.size))
                    step = im.einsum('ia,ijcn->ajcn', free, h)
                    res_d[(Ellipsis, rows[at])] = im.mag(im.reshape(
                        im.einsum('ajcn,jb->abcn', step, free),
                        (2, 2) + channels + (at.size,)))
                continue
            got = im.mag(_clough_tocher.evaluate(controls[:, k * 10:(k + 1) * 10],
                                      inside[at].T))
            # The magnitude, because immlib's ``reshape`` hands back a quantity
            # and a tensor will not hold one.
            res[(Ellipsis, rows[at])] = im.mag(
                im.reshape(got, channels + (at.size,)))
    return res_d if derivative else res


def powell_sabin_fit(geom, loc, values, corners, slopes, order, /, *,
                     whole=None, derivative=False):
    '''Fits a C1 piecewise quadratic through one triangle's data.

    The element is the Powell-Sabin one: the triangle is split into six by
    joining its incenter to its three corners and to the midpoint of each edge,
    and each sixth carries a quadratic Bezier patch. Its nine numbers are the
    value at each corner and the derivative there along each of the triangle's
    two edges, and they determine a piecewise quadratic that is C1 across the
    edges the pieces share. The construction is in ``euclib.types._powell_sabin``, with the
    derivation on the method's documentation page.

    **It needs nothing else.** The Clough-Tocher element's twelve numbers include
    the derivative *across* each edge, which a property does not carry and which
    therefore has to be estimated from the mesh --- which is what its ``whole``
    argument and its per-edge operator are for. This element does not read the
    mesh at all: nine numbers at three corners is exactly the freedom the split
    leaves, so ``whole`` is accepted and ignored, and a triangle's patch is built
    from its own corners alone.

    The split's point on an edge is that edge's *midpoint*. Both triangles
    sharing an edge compute it the same way without consulting each other, which
    is what conformity needs, and it is the only choice available in a mesh
    embedded in three dimensions --- where the segment joining two triangles'
    incenters, the classical recipe for it, need not meet their shared edge at
    all.

    This is the *quadratic* scheme, so it answers at order 2 and no other. The
    cubic scheme that is C1 across a split of the same kind is Clough-Tocher's.
    '''
    if order != 2:
        raise ValueError("the Powell–Sabin fit answers at order 2 only")
    coords = geom.coords
    dim = coords.shape[0]
    channels = tuple(values.shape[:-2])
    width = 1
    for entry in channels:
        width *= entry
    indices = asarray(geom.topo.indices)
    index = asarray(loc.index)
    weight = loc.weight
    (elements, back) = unique(index, return_inverse=True)
    (_, first) = unique(back, return_index=True)
    # The values, the slopes and the geometry's *coordinates* promoted together
    # decide the backend of the arrays built below, since all three are assigned
    # into them: the values directly, and the slope along each edge from a
    # gradient and a direction that belongs to the geometry. Promoting them
    # together rather than the array alone is what makes the assignment work in
    # both directions --- a tensor will not go into an array made as numpy, and
    # a numpy value will not go into a tensor.
    (values, whole, slopes, _) = im.promote(values, whole, slopes, geom.coords)
    like = whole
    # The result may be a tensor even when the data are arrays, because the
    # *position* or the geometry's *coordinates* may be one: what is assigned
    # into it is built from the weights and from the element's basis, and a
    # numpy result could not hold a tensor. It is promoted apart from ``like``
    # for that reason --- the numbers the element reads hold the data, which are
    # arrays in this case, and promoting those too would refuse them.
    res = _bspline._zeros_for(
        im.promote(whole, slopes, weight, geom.coords)[0],
        channels + (index.shape[0],))
    if derivative:
        # Two axes for a gradient --- the element's own --- and four for a
        # hessian: two in and two out, in the channel order a value has.
        lead = (2,) if derivative == 1 else (2, 2)
        res_d = _bspline._zeros_for(
            im.promote(whole, slopes, weight, geom.coords)[0],
            lead + channels + (index.shape[0],))
    for (slot, element) in enumerate(elements):
        here = indices[:, element]
        # The triangle's shape enters the element in exactly one place --- the
        # incenter --- and the incenter is the side lengths. Everything else is
        # barycentric arithmetic on the corners, which is to say it is the same
        # for every triangle.
        # Through immlib, since the coordinates may be a tensor: the element's
        # sides are what the incenter is computed from, and they must follow the
        # geometry's own arithmetic rather than converting it.
        sides = im.mag(im.stack([
            im.sqrt(im.sum(im.multiply(
                im.subtract(coords[:, here[two]], coords[:, here[one]]),
                im.subtract(coords[:, here[two]], coords[:, here[one]]))))
            for (one, two) in ((1, 2), (2, 0), (0, 1))]))
        centre = _powell_sabin.centre_weights(sides)
        # The nine numbers, in the order the element reads them: for each corner,
        # its value and the derivative along each of the triangle's two edges
        # from it.
        numbers = _bspline._zeros_for(like, (width, 9))
        for vertex in range(3):
            numbers[:, 3 * vertex] = im.mag(im.reshape(
                values[(Ellipsis, vertex, first[slot])], width))
            for (place, other) in enumerate(_powell_sabin.neighbours_of(vertex)):
                along = (coords[:, here[other]]
                         - coords[:, here[vertex]]).reshape(dim)
                numbers[:, 3 * vertex + 1 + place] = im.mag(im.reshape(
                    im.einsum('...d,d->...',
                              slopes[(Ellipsis, slice(None), here[vertex])],
                              along), width))
        # The controls through immlib, since a tensor of numbers multiplied by
        # the element's own numpy basis would reach numpy's reflected operator;
        # and the piece's value and its assignment through the magnitude, since
        # immlib hands back a quantity and a tensor will not hold one.
        ordinates = im.mag(im.matmul(numbers, _powell_sabin.basis(centre).T))
        rows = flatnonzero(back == slot)
        (pieces, inside) = _powell_sabin.sub_weights(weight[:, rows], centre)
        for k in range(len(_powell_sabin.PIECES)):
            at = flatnonzero(pieces == k)
            if at.size == 0:
                continue
            if derivative:
                # The patch's gradient in the *piece's* free weights, then
                # through the map to the triangle's. The map is affine and its
                # rows sum to one, so its free part --- what a step in one of
                # the triangle's weights does to one of the piece's --- is the
                # difference of its columns.
                d = _powell_sabin.evaluate_gradient(ordinates[:, _powell_sabin.SLOTS[k]],
                                          inside[at].T)     # (2, C..., n)
                m = asarray(im.mag(_powell_sabin.piece_map(
                    _powell_sabin.split_places(centre), _powell_sabin.PIECES[k])))
                # `w_i = sum_k M[i, k] L_k` with the third weight implied, so a
                # step in the triangle's *j*th free weight moves the piece's
                # *i*th by `M[i, j] - M[i, 2]`. The third *row* is not part of
                # it: the free coordinates are the first two weights and not
                # their difference from the third.
                free = m[:2, :2] - m[:2, 2:3]
                # `free[i, j]` is what a step in the triangle's *j*th free
                # weight does to the piece's *i*th, so the chain sums over `i`
                # with `j` left free --- the contraction is `free` and not its
                # transpose.
                if derivative == 1:
                    flat = im.reshape(d, (2, -1, at.size))
                    res_d[(Ellipsis, rows[at])] = im.mag(im.reshape(
                        im.einsum('ij,icq->jcq', free, flat),
                        (2,) + channels + (at.size,)))
                else:
                    # The hessian is the chain applied twice: the congruence
                    # `free^T H free`, the map from a position to a local
                    # coordinate being affine and so contributing no
                    # second-derivative term of its own.
                    h = im.reshape(
                        _powell_sabin.evaluate_hessian(ordinates[:, _powell_sabin.SLOTS[k]],
                                             inside[at].T),
                        (2, 2, -1, at.size))
                    step = im.einsum('ia,ijcn->ajcn', free, h)
                    res_d[(Ellipsis, rows[at])] = im.mag(im.reshape(
                        im.einsum('ajcn,jb->abcn', step, free),
                        (2, 2) + channels + (at.size,)))
                continue
            got = im.mag(_powell_sabin.evaluate(ordinates[:, _powell_sabin.SLOTS[k]], inside[at].T))
            res[(Ellipsis, rows[at])] = im.mag(
                im.reshape(got, channels + (at.size,)))
    return res_d if derivative else res


def catmull_rom_fit(geom, loc, values, corners, slopes, order, /, *,
                    whole=None, derivative=False):
    '''Fits the cardinal cubic through a segment's values.

    The other cubic fits here build a Hermite curve from the property's slopes,
    supplied or estimated from the mesh; this is the third way to get them, and
    the classical one. Catmull and Rom's rule takes a vertex's slope from its
    *neighbours*: the difference of the two, halved, with a one-sided difference
    at an end. It needs no solve and no gradient, and the curve it gives is the
    one the grid's ``catmull-rom`` method builds, sample for sample --- the
    method's documentation page shows the weights agree.

    The rule is read per *end of a segment*, which is what makes the sign
    unambiguous: a slope is a derivative along a direction, so for the segment
    from ``u`` to ``v`` the slope at ``u`` is the central difference *travelling
    towards* ``v``, and the slope at ``v`` is the one travelling towards ``u``,
    negated. A vertex between two segments gets the same number from either,
    which is what makes the curve C1.

    A supplied gradient is ignored: the rule is a function of the values, as it
    is on a grid, and mixing the two would give a curve that is neither.

    Parameters
    ----------
    geom : SimplexGeometry
        The geometry, whose elements are the segments.
    loc : object
        The local coordinates of the positions being asked about.
    values, corners, slopes, order
        As for every fit; ``slopes`` is not read.
    whole : array-like or None
        The property's values at *every* coordinate, which is where the slopes
        come from: a vertex's neighbours are other coordinates, and they need
        not be among the ones the positions happen to name.

    Raises
    ------
    ValueError
        If ``whole`` is not given, if ``order`` is not 3, or if a vertex meets
        more than two neighbours, which is a branch rather than a curve.
    '''
    if order != 3:
        raise ValueError("the Catmull–Rom fit answers at order 3 only")
    if whole is None:
        raise ValueError(
            "the Catmull-Rom fit reads each vertex's neighbours, which a"
            " segment's own corners do not determine; it needs the property's"
            " values at every coordinate, as `whole`")
    indices = asarray(geom.topo.indices)
    count = whole.shape[-1]
    # Each coordinate's neighbours, from the connectivity.
    neighbours = [set() for _ in range(count)]
    for (u, v) in zip(indices[0], indices[1]):
        neighbours[int(u)].add(int(v))
        neighbours[int(v)].add(int(u))
    # The rule is a curve's: a vertex's other neighbour is unambiguous only
    # where the vertex lies between two segments. A branch has as many
    # one-sided differences as it has other neighbours, and the lowest-index
    # one would make the answer depend on the numbering rather than on the
    # geometry.
    crowded = [i for (i, near) in enumerate(neighbours) if len(near) > 2]
    if crowded:
        raise ValueError(
            f"the Catmull-Rom fit follows a curve, but vertex {crowded[0]}"
            f" meets {len(neighbours[crowded[0]])} neighbours")

    def slope_towards(here, forward, /):
        '''The slope at a vertex, travelling towards one of its neighbours.

        The central difference with the vertex's *other* neighbour, halved --- or
        the one-sided difference when there is no other, which is a path's end.
        '''
        behind = sorted(w for w in neighbours[here] if w != forward)
        if not behind:
            return whole[..., forward] - whole[..., here]
        return (whole[..., forward] - whole[..., behind[0]]) / 2.0

    index = asarray(loc.index)
    # The weights are handed back as they are: they are built from the
    # positions, so a tensor position makes them tensors.
    weight = loc.weight
    (elements, back) = unique(index, return_inverse=True)
    (_, first) = unique(back, return_index=True)
    # Allocated in the backend of the values and the weights promoted together,
    # because the answer is a tensor when either is.
    res = _bspline._zeros_for(im.promote(whole, weight)[0],
                           whole.shape[:-1] + (index.shape[0],))
    if derivative:
        # One leading axis for a gradient, two for a hessian --- the same
        # convention the Bernstein fits use.
        lead = (1,) if derivative == 1 else (1, 1)
        dres = _bspline._zeros_for(im.promote(whole, weight)[0],
                                lead + whole.shape[:-1] + (index.shape[0],))
    for (slot, element) in enumerate(elements):
        (u, v) = (int(indices[0, element]), int(indices[1, element]))
        # Both slopes are derivatives with respect to the *same* parameter, the
        # fraction from u to v -- so the slope at v is the one travelling the
        # other way, negated.
        m_u = slope_towards(u, v)
        m_v = -slope_towards(v, u)
        rows = flatnonzero(back == slot)
        # The local weight is the first vertex's, so the fraction from u to v is
        # what it leaves of the unit sum.
        s = 1.0 - weight[0, rows]
        # The Hermite basis at the fraction along the segment. The basis is
        # differentiated in that fraction, which runs opposite to the local
        # weight, so the first derivative is negated; the second is not.
        terms = (whole[..., u][(Ellipsis, None)],
                 m_u[(Ellipsis, None)],
                 whole[..., v][(Ellipsis, None)],
                 m_v[(Ellipsis, None)])
        basis = _hermite_basis(s, derivative)
        if derivative == 1:
            dres[(Ellipsis, rows)] = im.mag(im.multiply(
                -1.0, _hermite(basis, terms)))
        elif derivative == 2:
            dres[(Ellipsis, rows)] = im.mag(_hermite(basis, terms))
        else:
            res[(Ellipsis, rows)] = im.mag(_hermite(basis, terms))
    return dres if derivative else res


def _hermite_basis(s, derivative=0, /):
    '''The four cubic Hermite basis functions at a fraction ``s``.

    The fraction runs from the segment's first corner to its second. The first
    derivative is the basis differentiated in ``s``; the second is its second
    derivative. Both are used only with the sign that the local weight's
    opposite direction requires.
    '''
    if derivative == 0:
        return (2.0 * s ** 3 - 3.0 * s ** 2 + 1.0,
                s ** 3 - 2.0 * s ** 2 + s,
                -2.0 * s ** 3 + 3.0 * s ** 2,
                s ** 3 - s ** 2)
    if derivative == 1:
        return (6.0 * s ** 2 - 6.0 * s,
                3.0 * s ** 2 - 4.0 * s + 1.0,
                -6.0 * s ** 2 + 6.0 * s,
                3.0 * s ** 2 - 2.0 * s)
    return (12.0 * s - 6.0, 6.0 * s - 4.0, -12.0 * s + 6.0, 6.0 * s - 2.0)


def _hermite(basis, terms, /):
    '''The four Hermite basis values against a segment's four terms.'''
    (b0, b1, b2, b3) = basis
    (t0, t1, t2, t3) = terms
    return im.add(im.add(im.multiply(b0, t0), im.multiply(b1, t1)),
                  im.add(im.multiply(b2, t2), im.multiply(b3, t3)))


def estimate_gradient(geom, prop, order, /):
    '''Estimates each coordinate's gradient from the values around it.

    A property need not carry derivative data, and a fit above linear needs it.
    When it does not, it comes from here: a least-squares fit of a polynomial of
    the interpolation's own order through each coordinate's neighbourhood,
    whose linear coefficients are that coordinate's gradient.

    **The estimate reproduces the polynomial.** The neighbourhood is every
    coordinate within a graph distance of the one being estimated, and the
    distance grows until the stencil holds at least as many coordinates as a
    polynomial of that order has coefficients. A value that a polynomial of the
    order could have produced therefore gives back that polynomial's own
    derivative, and the fit that uses it reproduces the polynomial exactly ---
    which is the point: the two ways of getting derivative data, supplied and
    estimated, should agree on the fields that the fit is meant to represent.

    **The coordinates advance together.** Each one's stencil starts as itself and
    grows by a graph step at a time, so at every turn they all hold the same
    number of coordinates, and the frames, designs, and solves of a whole turn
    are taken as arrays rather than one at a time. A turn is cut into blocks of
    ``_ESTIMATE_BLOCK`` coordinates, because the designs and the arrays built
    from them are ``(B, M, W)`` and a mesh's worth of those at once is what the
    estimate would be spending its memory on. Measured on a mesh of 133,103
    vertices at order 3, one block of 3,072 coordinates needs about 23 MB beyond
    the mesh, where taking the mesh in one turn needs about 878 MB --- and the
    second grows with the mesh where the first does not. The frames are taken for
    the block, the designs are built by the dimensions each stencil spans --- a
    stencil on a line spans one where the mesh around it spans three --- and each
    group of like ones is solved in one call.

    Two limits are worth knowing. A geometry with fewer coordinates within reach
    than the order needs cannot say what the polynomial was, and the estimate is
    then the shortest one that fits what there is --- the same graceful answer as
    a node whose neighbours leave a direction unmeasured, such as the nodes of a
    straight path, which say nothing about the gradient across it. And the
    stencil's size is fixed by the order rather than offered to the caller;
    a future version may expose it.

    A masked value is estimated like any other, and poisons the fit that uses it,
    which is the rule for the engine as a whole.

    Parameters
    ----------
    geom : SimplexGeometry
        The geometry the property belongs to.
    prop : Property
        The property to estimate a gradient for.
    order : int
        The order of the interpolation that needs the gradient, which is also
        the degree of the polynomial the estimate reproduces.

    Returns
    -------
    numpy.ndarray
        A ``(C..., D, N)`` gradient: the value's channel dimensions, the ``D``
        dimensions of the space, and one gradient per coordinate.
    '''
    # The estimate is the operator applied to the values, and the operator is
    # the mesh's: it is built when the geometry first asks for it and kept, so
    # this is a sparse matrix product rather than a fit recomputed per call.
    # `_estimate_gradient` below computes the same thing from the mesh directly
    # and is what the operator is held to.
    count = geom.coords.shape[1]
    # Which of the two paths is a question about the *coordinates*. The sparse
    # operator is a constant --- built once per mesh and cast to floats --- so
    # it cannot carry a graph, and a tensor's coordinates need the estimate
    # built from them on the call instead. `_estimate_gradient` is that
    # construction, and it is the same one the operator is held to, so the two
    # cannot drift apart.
    if getattr(geom.coords, 'requires_grad', False):
        return _estimate_gradient(geom.coords, asarray(geom.topo.simplices[1]),
                                  prop.value, order)
    # The values are handed back rather than converted: the operator is applied
    # in their backend now, so a tensor reaches that product and keeps its graph.
    return _gradient_from_operator(
        geom.interp_data[f'gradient_{order}'], prop.value,
        geom.coords.shape[0], count)


def _operator_product(operator, values, width, /):
    """A SciPy operator applied to values, in the values' own backend.

    A SciPy matrix times a torch tensor converts the tensor --- and fails
    outright for one that requires a gradient --- so when the values are a tensor
    the operator is carried into their backend and applied there. The product is
    taken the other way round from SciPy's, because a sparse product puts its
    sparse operand on the left: the operator is (R, N), so it multiplies the
    values' transpose and the answer is transposed back.

    **It is applied a fixed number of times per interpolation, over the whole
    mesh**, however many positions are asked about: an estimate is a function of
    the mesh and the property's values, and a position is not among its
    arguments. Once for a gradient estimate, and twice in all for
    Clough-Tocher, whose per-edge datum is an estimate of its own. So its cost
    is a property of the mesh's size and not of the query, which is what makes
    it affordable. Measured on a mesh of 20,000 coordinates: 0.080 ms through
    SciPy for an array-valued property, and 0.840 ms through torch for a
    tensor-valued one. **The two differ by ten times**, which is torch's sparse
    kernel and not the price of tracking a gradient --- a ``requires_grad``
    operand, one that does not require it, and one under ``torch.no_grad()`` all
    measure the same 0.83 ms, so the gap is there whether or not there is a
    gradient to track. Building the torch view is not part of it either: it is
    4.8 us, because ``torch.as_tensor`` shares the SciPy array's memory when the
    dtypes match, so there is nothing there worth caching.

    Parameters
    ----------
    operator : scipy.sparse.spmatrix
        A ``(R, N)`` operator over the geometry's coordinates.
    values : array-like
        An ``(width, N)`` matrix of values.
    width : int
        How many rows ``values`` has.

    Returns
    -------
    array-like
        The ``(width, R)`` result, in the values' backend.
    """
    # The magnitude, because a caller may hand over what immlib returned rather
    # than an array: a quantity reaches torch's sparse dispatch, which has no
    # handler for it, rather than the product.
    values = im.mag(values)
    if hasattr(values, 'requires_grad'):
        import torch
        # The operator is a constant and the values are the caller's, so it is
        # the operator that takes their dtype rather than the reverse: one SciPy
        # builds in float64 would otherwise refuse to meet a float32 tensor.
        application = torch.sparse_csr_tensor(
            torch.as_tensor(operator.indptr),
            torch.as_tensor(operator.indices),
            torch.as_tensor(operator.data, dtype=values.dtype),
            size=tuple(operator.shape))
        return torch.sparse.mm(application, values.T).T
    return values @ operator.T


def _gradient_from_operator(operator, values, dim, count, /):
    """One property's estimated gradient, from an operator and its values.

    The channels are flattened because the operator is applied to each of them
    at once: a matrix product with the operator's transpose is one call where a
    product per channel would be as many as there are channels.
    """
    channels = tuple(values.shape[:-1])
    width = 1
    for entry in channels:
        width *= entry
    # The values are handed back rather than converted: the operator is applied
    # in their backend, so a tensor reaches that product and keeps its graph.
    applied = _operator_product(operator, values.reshape((width, count)),
                                width)                             # (C, D*N)
    return applied.reshape((width, dim, count)).reshape(
        channels + (dim, count))


def _stencil_frames(steps, /):
    '''An orthonormal frame for each stencil, built without an SVD.

    The frame's rows span the directions a stencil's displacements reach, and
    the gradient fit is written in it. An SVD is the usual way to find such a
    frame, but its derivative is undefined when two singular values are equal,
    which is exactly what a stencil arranged symmetrically gives: a square
    lattice's equal spans in two directions, or a flat sheet's third singular
    value sitting at zero. `torch.linalg.svd` warns that its gradients are
    finite only when the singular values do not repeat, and such a tie leaves
    the derivative of an estimated gradient undefined --- it comes back NaN.

    Gram--Schmidt has no such tie. It selects the stencil's first displacement
    with a useful component, projects the rest onto what has already been
    chosen, and normalizes; the result depends smoothly on the displacements
    as long as the selected ones are independent, which the rank tolerance
    ensures. Which displacement is selected is a decision, so it is made on
    detached lengths, but the vectors themselves stay in the graph.

    This is used only when the coordinates require a gradient. With plain
    arrays there is no derivative to protect and the batched SVD is faster.

    Parameters
    ----------
    steps : torch.Tensor
        A ``(B, M, D)`` tensor of displacements, one stencil per block entry.

    Returns
    -------
    frames : torch.Tensor
        A ``(B, D, D)`` tensor whose first ``room`` rows of each stencil are
        orthonormal and span its displacements.
    rooms : numpy.ndarray
        The number of directions each stencil spans, one per block entry.
    '''
    import torch

    (batch, count, dim) = steps.shape
    lengths = torch.linalg.vector_norm(steps.detach(), dim=-1)
    threshold = _RANK_TOLERANCE * lengths.max(dim=1).values
    remaining = torch.ones((batch, count), dtype=torch.bool,
                           device=steps.device)
    rows = torch.arange(batch, device=steps.device)
    basis = []
    rooms = torch.zeros(batch, dtype=torch.long, device=steps.device)
    for k in range(dim):
        residual = steps
        for chosen in basis:
            projection = (residual * chosen[:, None, :]).sum(dim=-1,
                                                             keepdim=True)
            residual = residual - projection * chosen[:, None, :]
        live = torch.linalg.vector_norm(residual, dim=-1)
        norms = live.detach()
        valid = remaining & (norms > threshold[:, None])
        has = valid.any(dim=1)
        index = valid.to(torch.int8).argmax(dim=1)
        picked = residual[rows, index]
        # The live length, not the detached one: a unit vector's derivative
        # includes the derivative of its length, and dividing by a constant
        # would leave a radial error in every gradient built from the frame.
        picked_norm = live[rows, index].clamp_min(1e-30)
        vector = picked / picked_norm[:, None]
        # A stencil that spans fewer than `dim` directions has no k-th vector;
        # its remaining rows are never read, because the caller only takes the
        # first `rooms` of them. A coordinate axis keeps the tensor's shape and
        # avoids dividing by a length that is zero.
        axis = torch.eye(dim, dtype=steps.dtype,
                         device=steps.device)[k].expand(batch, dim)
        basis.append(torch.where(has[:, None], vector, axis))
        rooms = rooms + has.to(torch.long)
        remaining[rows, index] = remaining[rows, index] & ~has
    return (torch.stack(basis, dim=1), rooms.cpu().numpy())


def _gradient_blocks(coords, edges, order, /):
    '''Yields the operator that turns a stencil's values into a gradient.

    For each coordinate this yields the coordinates its stencil holds, their
    positions, and the operator that takes the values there to the gradient at
    the coordinate --- a ``(D, M)`` block and a many-at-once ``(B, D, M)`` one,
    since the coordinates are taken in blocks and in runs of equal stencil size.

    **The stencil and the operator are both the mesh's.** Which coordinates
    make up a stencil, how many directions it spans, whether a polynomial of the
    order is determined by it and at what degree --- none of that reads the
    *values*. What is left is linear in them, so everything here is a fixed
    operator on the values, and the same one for every property and every call.
    The estimator below applies it; ``_gradient_operator`` collects it into a
    sparse matrix; both consume this one description of it, so there is no
    second place where the stencils are decided.
    '''
    (dim, count) = (coords.shape[0], coords.shape[1])
    if count == 0:
        return
    neighbours = _neighbours(edges, count)
    stencils = [[i] for i in range(count)]
    pending = arange(count)
    stuck = []
    while pending.size:
        # A stencil grows by whole rings of the neighbourhood, so a turn brings
        # one node some number of others, and the coordinates of one turn do not
        # all hold the same number. They are taken in runs of equal size, and
        # each run in blocks of `_ESTIMATE_BLOCK` of them.
        sizes = asarray([len(stencils[i]) for i in pending])
        order_of = argsort(sizes, kind='stable')
        pending = pending[order_of]
        sizes = sizes[order_of]
        growing = []
        start = 0
        while start < pending.size:
            stop = start
            while stop < pending.size and sizes[stop] == sizes[start]:
                stop += 1
            size = int(sizes[start])
            for here in range(start, stop, _ESTIMATE_BLOCK):
                block = pending[here:min(here + _ESTIMATE_BLOCK, stop)]
                points = asarray([stencils[i] for i in block])    # (B, M)
                # Through immlib, and it is the whole point of this function
                # carrying a graph: the steps are differences of the
                # coordinates and the frames are the directions those steps
                # span, so a tensor's coordinates reach the operator through
                # them. `permute` and not `transpose`, which on a tensor takes
                # two axes rather than a permutation.
                steps = im.mag(im.subtract(
                    im.permute(coords[:, points], (1, 2, 0)),
                    im.permute(coords[:, block], (1, 0))[:, None, :]))
                if getattr(steps, 'requires_grad', False):
                    # A symmetric stencil gives the same singular values in two
                    # directions, and `torch.linalg.svd`'s derivative is not
                    # finite when singular values repeat --- so the frame is
                    # built by Gram--Schmidt instead, whose derivative is
                    # defined wherever the chosen directions are independent.
                    # See `_stencil_frames`.
                    (frames, room_counts) = _stencil_frames(steps)
                    rooms = maximum(room_counts, 1)
                else:
                    (_, lengths, frames) = im.svd(steps, full_matrices=False)
                    # How many directions the stencil spans. The rest of the
                    # frame counts for nothing, which is the same as treating
                    # the stencil as flat in those directions, and a stencil
                    # that spans nothing at all is still given one direction to
                    # be fit along.
                    #
                    # On the *magnitudes*: how many directions a stencil spans
                    # is a comparison, so it is a selection, and a selection
                    # has no derivative to keep.
                    # `to_array(..., detach=True)` and not `asarray`: a tensor
                    # that requires a gradient has no array to convert to,
                    # which is the whole reason this function is translated.
                    widths = to_array(lengths, detach=True)
                    rooms = maximum(
                        (widths > _RANK_TOLERANCE * widths[:, :1]).sum(axis=1),
                        1)
                for room in unique(rooms):
                    rows = flatnonzero(rooms == room)
                    # The basis the fit is written in. Where a stencil spans the
                    # whole space --- the usual case, and every stencil of a
                    # mesh that is not a sheet --- *any* orthonormal basis will
                    # do, because the answer does not depend on which one: the
                    # coefficients rotate with the frame and the gradient they
                    # give back does not. So the ambient axes are used, and they
                    # are constants --- which keeps the singular *vectors* out of
                    # the differentiated expression entirely.
                    #
                    # That matters because their backward is undefined when a
                    # pair of singular values ties, which a symmetric stencil
                    # gives exactly: see the warning on `torch.linalg.svd`, and
                    # see the note by `local` below. A stencil that does not span
                    # the space --- a sheet's, or one with a single point ---
                    # still needs a basis for the part it does span, and takes
                    # the decomposition's.
                    if int(room) == dim:
                        here_frames = broadcast_to(
                            eye(dim), (len(rows), dim, dim))
                    else:
                        here_frames = frames[rows]
                    (basis, linear, design) = _block_design(
                        steps[rows], here_frames, int(room), order)
                    if len(basis) > size:
                        # Fewer coordinates than the polynomial has monomials:
                        # no rank of the design can settle this, and these grow.
                        growing.extend(block[rows].tolist())
                        continue
                    # One decomposition of the design answers both questions
                    # asked of it: its rank says whether the stencil determines
                    # the polynomial, and its singular values give the solve.
                    # Asking `matrix_rank` and `pinv` separately decomposes the
                    # same matrix twice, which on a mesh of any size is the
                    # greater part of what the estimate costs.
                    (left, singular, right) = im.svd(design,
                                                     full_matrices=False)
                    # The rank test is a selection, so it is taken on the
                    # magnitudes and detached; the singular values themselves
                    # stay in their backend, since `inverse` is built from them.
                    (mag_left, mag_singular, mag_right) = (
                        to_array(one, detach=True)
                        for one in (left, singular, right))
                    cutoff = (mag_singular[:, :1]
                              * max(mag_left.shape[1], mag_right.shape[1])
                              * _FLOAT_EPSILON)
                    keep = mag_singular > cutoff
                    settled = keep.sum(axis=1) == len(basis)
                    if settled.any():
                        chosen = rows[settled]
                        # The design's pseudo-inverse, which is the least-norm
                        # solution of the fit, and then the two indices that
                        # pick the gradient out of the solved coefficients. A
                        # rank-deficient design has singular values dropped by
                        # the same cutoff the rank test used, which is what
                        # `pinv` would do --- `lstsq` takes one design and one
                        # right-hand side rather than a stack of either, and
                        # for a design of full rank the two agree to within the
                        # drivers' rounding.
                        # Through `pinv` and not by hand out of the singular
                        # vectors: the hand-rolled form differentiates through
                        # `U` and `V` separately, and that backward is undefined
                        # when a pair of singular values ties --- see the
                        # warning on `torch.linalg.svd`, which says the
                        # gradients "will only be finite when A does not have
                        # repeated singular values". `rtol` is the rank test's
                        # own relative threshold, so the same directions are
                        # dropped and the answer is unchanged.
                        local = im.mag(im.pinv(
                            design[settled],
                            rtol=(max(design.shape[1], design.shape[2])
                                  * _FLOAT_EPSILON)))
                        # The operator: what the gradient is, per unit of each
                        # stencil coordinate's value. Each settled row is
                        # multiplied by *its own* frame --- the one the design
                        # was written in --- so the selection follows `chosen`.
                        yield (block[chosen], points[chosen],
                               im.mag(im.einsum(
                                   'grm,grd->gdm', local[:, linear, :],
                                   here_frames[settled][:, :room, :])))
                    growing.extend(block[rows[~settled]].tolist())
            start = stop
        # What is left grows by a ring of the neighbourhood, unless the geometry
        # has no more to give it, in which case it is fit at whatever degree its
        # neighbourhood determines.
        pending = []
        for i in growing:
            wider = _stencil(neighbours, i, len(stencils[i]) + 1)
            if len(wider) == len(stencils[i]):
                stuck.append(i)
            else:
                stencils[i] = wider
                pending.append(i)
        pending = asarray(pending, dtype=int)
    for i in stuck:
        (step, frame, room) = _stencil_frame(coords, stencils[i], i)
        degree = order
        (basis, linear, design) = _monomial_design(step, frame, room, degree)
        while degree > 1 and (
                len(basis) > len(stencils[i])
                or linalg.matrix_rank(to_array(design, detach=True))
                < len(basis)):
            degree -= 1
            (basis, linear, design) = _monomial_design(step, frame, room,
                                                       degree)
        # The operator is the solve applied to a unit right-hand side, which
        # gives the same answer as solving for the values directly --- the
        # least-squares solution is linear in them --- and is what lets this
        # coordinate be handled the same way as the settled ones. The solve is
        # `lstsq` and not the pseudo-inverse the batched path takes, because a
        # stencil that has run out of neighbours is rank-deficient by
        # construction, and this is the path where that matters.
        operator = im.mag(im.matmul(
            im.mag(frame[:room]).T,
            im.mag(im.lstsq(design,
                            eye(to_array(design, detach=True).shape[0])))[0]
            [linear]))                                           # (D, M)
        # One coordinate, in the same shapes the blocks above come in.
        yield (asarray([i]), asarray(stencils[i])[None, :],
               operator[None, :, :])


def _estimate_gradient(coords, edges, values, order, /):
    '''The estimate, from the fields it reads rather than from an object.

    A geometry's ``interp_data`` is a calc, and a calc is given fields and not
    the object they came from, so the work is written here where both can reach
    it.
    '''
    (dim, count) = (coords.shape[0], coords.shape[1])
    channels = tuple(values.shape[:-1])
    if count == 0:
        return zeros(channels + (dim, count))
    # The channels are flattened for the solves --- one column of the
    # right-hand side per channel --- and folded back into the answer at the
    # end. A solve with a stack of right-hand sides is one call where a solve
    # per channel would be as many as there are channels.
    width = 1
    for c in channels:
        width *= c
    # The values *and* the coordinates promoted together: this is the one place
    # that turns a stencil's values into a gradient directly rather than
    # through the sparse operator, so it is where a tensor's coordinates have
    # to be able to reach --- and the result is assigned into both ways round.
    (values, coords) = im.promote(values, coords)
    res = _bspline._zeros_for(values, channels + (dim, count))
    flat = im.mag(im.reshape(values, (width, count)))
    for (nodes, points, operator) in _gradient_blocks(coords, edges, order):
        rhs = im.mag(im.permute(flat[:, points], (1, 2, 0)))      # (B, M, C)
        hull = im.mag(im.einsum('bdm,bmc->bcd', operator, rhs))   # (B, C, D)
        for (b, node) in enumerate(nodes):
            # Assigned rather than scattered, which a tensor accepts --- it is
            # numpy *into* a tensor that it does not.
            res[Ellipsis, :, node] = im.mag(im.reshape(hull[b],
                                                       channels + (dim,)))
    return res


def _gradient_operator(coords, edges, order, /):
    '''The operator that turns a property's values into its estimated gradient.

    A sparse matrix of shape ``(D*N, N)`` whose rows are laid out as a
    gradient is: the first ``N`` of them are the first dimension's derivative at
    each coordinate, then the next ``N`` are the second's, and so on. Applied as
    ``operator @ values`` it gives a vector that reads back as ``(D, N)``; a
    property with channels applies it to each channel, as
    ``values.reshape((C, N)) @ operator.T``.

    **It is the same matrix for every property and every call**, which is the
    point of having it: everything the estimate does that is not linear in the
    values is a function of the mesh --- which coordinates make up a stencil,
    the directions it spans, whether a polynomial of the order is determined by
    it --- and what is left is linear. So an estimate is one sparse matrix
    applied to the values, and the matrix can be found once per mesh rather
    than the estimate being computed once per call. Measured: the estimate is
    linear in the values to 1e-13, and the operator here reproduces it to the
    same.

    The stencils come from ``_gradient_blocks``, which is where they are
    decided; this only collects the blocks it yields.
    '''
    from scipy.sparse import coo_matrix
    # Detached, and it must be: the operator is a *constant* --- it encodes
    # which stencil each coordinate settles on and what the fit over it is, so
    # it is the same for every property and every call, which is the whole
    # reason it is cached per mesh. A SciPy matrix cannot hold a graph, and the
    # entries are cast to floats below, which a tensor requiring a gradient
    # refuses. What that costs is the *estimated* gradient's own derivative with
    # respect to the coordinates; the estimate's derivative with respect to the
    # values is untouched, since that flows through the values and not through
    # the operator.
    coords = to_array(coords, detach=True)
    (dim, count) = (coords.shape[0], coords.shape[1])
    rows = []
    columns = []
    entries = []
    for (nodes, points, operator) in _gradient_blocks(coords, edges, order):
        width = points.shape[1]
        for (b, node) in enumerate(nodes):
            for axis in range(dim):
                rows.extend([axis * count + int(node)] * width)
                columns.extend(int(x) for x in points[b])
                entries.extend(float(x) for x in operator[b, axis])
    return coo_matrix((entries, (rows, columns)),
                      shape=(dim * count, count)).tocsr()


def _block_design(steps, frames, room, degree, /):
    '''Returns the design matrix of each of several stencils at once.

    This is ``_monomial_design`` for a block of stencils: the polynomial is
    written in each stencil's own frame, so the design is over the directions
    that stencil spans, and the whole block is built with array operations ---
    the monomials are raised over the block at once, and the block axis is kept
    beside the corner axis rather than being one of the powers.

    Parameters
    ----------
    steps : numpy.ndarray
        A ``(B, M, D)`` array of each stencil's displacements from its node.
    frames : numpy.ndarray
        A ``(B, D, D)`` array of the directions each stencil spans.
    room : int
        How many of those directions count.
    degree : int
        The degree of the polynomial.

    Returns
    -------
    basis : list of tuple of int
        The exponents of the monomials, as ``monomial_exponents`` gives them.
    linear : list of int
        Where the gradient's monomials sit among them.
    design : numpy.ndarray
        A ``(B, M, W)`` array of the monomials at each stencil's coordinates.
    '''
    basis = monomial_exponents(room, degree)
    linear = [basis.index(tuple(1 if b == a else 0 for b in range(room)))
              for a in range(room)]
    exponents = asarray(basis)
    # Through immlib, so that a tensor's *coordinates* reach here with their
    # derivative: `steps` is a difference of them and `frames` a frame they
    # span, and a numpy product of the two would drop whatever graph they had.
    local = im.mag(im.matmul(steps,
                             im.permute(frames[:, :room, :], (0, 2, 1))))
    # No permutation: the new axis the monomials go on is the third of four,
    # and `local[:, :, None, :]` against `exponents[None, None, :, :]`
    # broadcasts it there unaided.
    design = im.mag(im.prod(
        im.pow(local[:, :, None, :], exponents[None, None, :, :]), axis=-1))
    return (basis, linear, design)


def _stencil_frame(coords, stencil, node, /):
    '''Returns a stencil's displacements, the directions it spans, and how many.

    A path's nodes lie on a line *whatever* it is placed in --- a diagonal path
    in the plane no less than an axis-aligned one --- so a fit of the line's own
    dimension is determined where a fit of the plane's is not. The frame's rows
    are the directions the stencil spans, and the rest count for nothing, which
    is the same as treating them as flat.
    '''
    step = im.mag(im.subtract(coords[:, stencil],
                              coords[:, node:node + 1])).T        # (M, D)
    if getattr(step, 'requires_grad', False):
        # As in `_gradient_blocks`: a symmetric stencil's singular values tie,
        # and the SVD's derivative is undefined there.
        (frames, rooms) = _stencil_frames(im.mag(step)[None, :, :])
        return (step, im.mag(frames[0]), max(int(rooms[0]), 1))
    (_, sizes, frame) = im.svd(step, full_matrices=False)
    # How many directions it spans is a comparison --- a selection --- so it is
    # taken on the magnitudes and detached.
    widths = to_array(sizes, detach=True)
    room = ((widths > _RANK_TOLERANCE * widths[0]).sum()
            if len(widths) else 0)
    return (step, frame, max(room, 1))


def _monomial_design(step, frame, room, degree, /):
    '''Returns a polynomial basis and the least-squares design matrix for it.

    The polynomial is written in the stencil's own frame, so the design is over
    the `room` directions the stencil actually spans. The returned linear
    indices pick the gradient's components out of the solved coefficients in the
    axes' own order: the monomials are ordered by their exponents rather than by
    axis, so taking them in order would transpose the components.
    '''
    basis = monomial_exponents(room, degree)
    linear = [basis.index(tuple(1 if b == a else 0 for b in range(room)))
              for a in range(room)]
    exponents = asarray(basis)
    local = im.mag(im.matmul(step, im.mag(frame[:room]).T))       # (M, room)
    design = im.mag(im.prod(
        im.pow(local[:, None, :], exponents[None, :, :]), axis=-1))
    return (basis, linear, design)


def _interp_grid(geom, prop, loc, method, order, border, /):
    '''Interpolates a grid's property at index-space coordinates.

    Returns
    -------
    res : array-like
        The values, with the property's channel dimensions and one value per
        position. A tensor argument gives a tensor.
    drawn : list of ``(indices, active)`` pairs
        The cell indices whose values the result draws on, as one index array
        per axis with the position axis last, and the positions at which each
        cell has a nonzero weight.
    '''
    shape = tuple(geom.shape)
    parts = [_flat(getattr(loc, f)) for f in loc._fields]
    # The values are handed back as they are rather than converted to numpy: a
    # property's values may be a torch tensor, and converting would both fail
    # for one that requires a gradient and throw away the backend the
    # interpolation's arithmetic has to follow. A property normalizes its value
    # when it is built, so this is only a guard for the list a caller may pass.
    values = prop.value
    if order == 0:
        idx = tuple(_nearest_cell(p, s) for (p, s) in zip(parts, shape))
        return (values[(Ellipsis,) + idx],
                [(idx, ones(parts[0].shape[0], dtype=bool))])
    if method == 'polynomial' and order in _GRID_FIT_ORDERS:
        # A fit of a block of cells, not a convolution of a kernel.
        return _fit_cells(values, parts, shape, order, border)
    if (method, order) not in GRID_KERNELS:
        raise NotImplementedError(
            f"no kernel is built for {method!r} on a grid at order {order}")
    (kernel, start, count) = GRID_KERNELS[(method, order)]
    normalize = (method, order) in GRID_NORMALIZED
    if method == 'spline':
        # A spline convolves its *coefficients*, not its values, and those come
        # with a margin of the boundary extension at each end of every axis ---
        # so the stencil is shifted into the padded array's indexing, and a
        # position inside the grid never reaches its edge.
        if prop.interp == (method, order):
            # The property's own method, so the coefficients it caches are the
            # ones wanted. A read that asks for a spline the property does not
            # carry cannot use that cache -- it is a filter of the same values
            # at a different degree -- and filters them here instead.
            (coefficients, first) = prop.prefiltered
        else:
            (coefficients, first) = _bspline.prefilter(values, shape, border,
                                                    order)
        # Handed back as it is, like the values: the coefficients may be a tensor
        # that requires a gradient, and converting would both fail and lose it.
        padded = tuple(coefficients.shape[-len(shape):])
        shifted = [(p - first[axis]) for (axis, p) in enumerate(parts)]
        (res, drawn) = _convolve_cells(coefficients, shifted, padded, kernel,
                                       start, count, border, normalize)
        # The convolution indexed the padded coefficients, but the mask is
        # indexed by the grid's own cells. Put each drawn index back where it
        # came from; an index in the margin names an extended cell, which
        # `_fold` maps to the real cell that extension stands for.
        moved = [(tuple(_fold(index + first[axis], shape[axis], border)
                        for (axis, index) in enumerate(indices)), active)
                 for (indices, active) in drawn]
        return (res, moved)
    return _convolve_cells(values, parts, shape, kernel, start, count, border,
                           normalize)


def _nearest_cell(p, s, /):
    '''The index of the cell nearest an index-space position.

    The position is taken as a plain array first, detaching it if it is a tensor:
    which cell a position falls in is a *choice*, and nothing downstream of the
    choice is differentiable with respect to it. The same applies to the stencil
    a kernel's weights are taken over.
    '''
    return asarray(floor(im.to_array(p) + 0.5)).clip(0, s - 1).astype(int)


def _fold(index, size, border, /):
    '''The real cell an index outside the grid stands for, under an extension.

    A kernel reaches past the grid's edge whenever a position is within half a
    cell of one, and what it finds there is a choice. Each choice is a rule that
    carries an index outside ``[0, size)`` back inside, and because the rule is
    the same for every cell of the axis the extension is symmetric in the sense
    that folding the *data* and folding the *kernel* come to the same thing.

    Parameters
    ----------
    index : numpy.ndarray
        Integer cell indices, possibly negative or past the end.
    size : int
        The number of cells along the axis.
    border : str
        One of ``euclib.abc.BORDER_EXTENSIONS``.

    Returns
    -------
    numpy.ndarray
        The indices within ``[0, size)`` whose values stand in for those.
    '''
    index = asarray(index)
    if border == 'constant':
        # The edge value repeats: . . . a a b c d e e . . .
        return clip(index, 0, size - 1)
    if border == 'half-symmetric':
        # The edge value repeats once and then the data reflects about it:
        # . . . b a a b c d e e . . .
        period = 2 * size
        return minimum(index % period, (period - 1 - index) % period)
    # Whole-sample symmetric: the reflection is about the edge value itself, so
    # that value appears once per period rather than twice: . . . b a b c d e d .
    period = 2 * size - 2
    if period == 0:
        # A single-cell axis has nowhere to reflect to.
        return zeros(index.shape, dtype=int)
    return minimum(index % period, (period - index) % period)


def linear_kernel(t, /):
    '''The triangular kernel a linear interpolation convolves with.

    Its value at an integer is one at zero and zero at the others, which is what
    makes the method interpolating, and it is supported on one cell, so a
    position draws on the two samples that straddle it.
    '''
    return im.maximum(im.subtract(1.0, abs(t)), 0.0)


def cubic_kernel(t, alpha=-0.5, /):
    '''The cubic convolution kernel, two pieces supported on two cells.

    The standard one, on the standard parameter: with ``alpha`` of minus a half
    the kernel's moments up to the second vanish, so the method reproduces
    quadratics and has approximation order 3. It interpolates --- one at zero,
    zero at the other integers --- and is C1 at the knots.

    Parameters
    ----------
    t : array-like
        The distances to evaluate at.
    alpha : float, optional
        The slope of the kernel at a knot. The default is the one that
        reproduces quadratics.

    Returns
    -------
    numpy.ndarray
        The weights.
    '''
    t = abs(t)
    # Both range guards, and through immlib: a kernel is evaluated at a distance
    # from a position, so a tensor position has to stay a tensor here, and the
    # outer piece must be zero across the inner range rather than added to it.
    inside = im.where(im.less_equal(t, 1.0),
                      im.add(im.subtract(im.multiply(alpha + 2.0, im.pow(t, 3)),
                                         im.multiply(alpha + 3.0, im.pow(t, 2))),
                             1.0), 0.0)
    outside = im.where(im.multiply(im.greater(t, 1.0), im.less(t, 2.0)),
                       im.add(im.subtract(im.multiply(alpha, im.pow(t, 3)),
                                          im.multiply(5.0 * alpha, im.pow(t, 2))),
                              im.subtract(im.multiply(8.0 * alpha, t),
                                          4.0 * alpha)), 0.0)
    return im.add(inside, outside)


#: The kernel each grid method convolves with, the lowest *cell offset* its
#: stencil uses, and how many cells follow. The B-splines' stencils are of
#: different widths --- three cells for the quadratic, four for the cubic --- so
#: a symmetric "half-width either side" would not describe them.
GRID_KERNELS = {
    ('polynomial', 1): (linear_kernel, 0, 2),
    ('bezier', 1): (linear_kernel, 0, 2),
    ('catmull-rom', 3): (cubic_kernel, -1, 4),
    # The quadratic basis reaches one and a half cells, so which three of the
    # four candidates a position draws on depends on where in its cell it falls
    # -- near the cell's centre it is the lower three, near an edge the upper
    # three. Giving it four and letting the kernel zero the far one is what
    # makes a single stencil work, and is why this one is wider than the basis
    # alone would suggest.
    ('spline', 2): (_bspline.bspline2, -1, 4),
    ('spline', 3): (_bspline.bspline3, -1, 4),
    # Lanczos reaches n samples either way, so its stencil is 2n wide.
    ('lanczos', 2): (_bspline.lanczos2, -1, 4),
    ('lanczos', 3): (_bspline.lanczos3, -2, 6),
}

#: The degrees a grid will fit a monomial basis at. Above linear, because at
#: degrees 0 and 1 the fit *is* the nearest cell and the linear blend, which have
#: their own paths; a monomial fit of a degree-1 field through more than its own
#: coefficients gives the same answer only when the data lies on one.
_GRID_FIT_ORDERS = (2, 3)

#: The methods whose weights do not sum to one, and so must be divided by their
#: sum at each position. The Lanczos kernels are approximations to the sinc and
#: miss the partition of unity the polynomial kernels get from their moments; the
#: B-splines would too, which is what their prefilter is for.
GRID_NORMALIZED = (('lanczos', 2), ('lanczos', 3))


def _half_width(degree, d, /):
    '''The smallest half-width whose cube of cells determines the degree.

    A polynomial of total degree ``degree`` in ``d`` dimensions has
    ``binom(d + degree, degree)`` coefficients, and a fit needs at least that
    many cells; the block is a cube, so its width comes from the degree rather
    than being free --- and it grows by a factor of ``2d + 1`` per degree.
    '''
    need = len(monomial_exponents(d, degree))
    width = 0
    while (2 * width + 1) ** d < need:
        width += 1
    return width


def _fit_cells(values, parts, shape, degree, border, /):
    '''Fits the monomial basis of a degree to the cells around each position.

    Unlike every other grid method, this one is not a convolution: the weights
    depend on the position rather than on its offset alone, so each position
    gets its own solve. That is what a *fit* costs, and it is also why the
    method is discontinuous --- two positions either side of a cell boundary fit
    different blocks of cells, and their polynomials need not agree.

    The local coordinates are measured *from the position*, so the polynomial's
    constant coefficient is its value there and nothing has to be evaluated; and
    they are scaled to the block's half-width, so the monomials span a
    comparable range whatever the degree --- a wide block in cell units would
    otherwise make the solve ill-conditioned.

    Parameters
    ----------
    values : array-like
        The property's values, with its channel dimensions leading.
    parts : sequence of array-like
        The index-space position along each axis, as a length-``Q`` vector.
    shape : tuple of int
        The grid's extent.
    degree : int
        The total degree of the monomial basis.
    border : str
        One of ``euclib.abc.BORDER_EXTENSIONS``: what stands in for the cells
        outside the grid that a block near an edge reaches. Folding can name one
        cell twice, which leaves the solve under-determined rather than wrong ---
        ``lstsq`` answers with the least-norm fit.

    Returns
    -------
    res : array-like
        The values, one per position, with the channel dimensions leading. A
        tensor argument gives a tensor.
    drawn : list of ``(indices, active)`` pairs
        The cells the result draws on, as one index array per axis with the
        position axis last, and the positions at which each cell has a nonzero
        weight. Every cell of a block enters the fit, so every entry is active.
    '''
    (d, q) = (len(shape), parts[0].shape[0])
    width = _half_width(degree, d)
    powers = monomial_exponents(d, degree)
    # The value at the position is the polynomial's constant coefficient.
    constant = powers.index((0,) * d)
    channels = values.shape[:values.ndim - d]
    # The answers are collected and stacked at the end rather than assigned into
    # an array allocated beforehand: the backend follows the arguments, and with a
    # tensor position and numpy values the answer is a tensor, so a result
    # allocated from the values alone could not hold it. Stacking has no opinion
    # about the backend and needs nothing allocated.
    got_all = []
    offsets = asarray(list(product(range(-width, width + 1), repeat=d)))
    scale = width + 0.5
    drawn_cells = []
    for at in range(q):
        # The block a position fits over is chosen, like a kernel's stencil, so
        # the position is detached to read it: nothing downstream of the choice
        # depends on the position, while the design built below does.
        base = [int(floor(im.to_array(parts[axis][at]))) for axis in range(d)]
        # Each cell of the block, folded into the grid by the extension, and its
        # offset from the position scaled to the block's own half-width.
        (cells, local) = ([], [])
        for k in range(offsets.shape[0]):
            here = [_fold(int(base[axis] + offsets[k, axis]), shape[axis],
                          border) for axis in range(d)]
            cells.append(here)
            local.append([im.divide(
                im.subtract(base[axis] + offsets[k, axis], parts[axis][at]),
                scale) for axis in range(d)])
        # The design is built with immlib's arithmetic, not numpy's: it is a
        # function of the *position*, so a position given as a tensor has to give
        # a tensor design, and the linear solve below is then differentiable with
        # respect to both the design and the values.
        design = im.stack([im.stack(
            [im.prod(im.stack([im.pow(local[k][axis], power[axis])
                               for axis in range(d)]), axis=0)
             for power in powers]) for k in range(len(cells))])
        index = asarray(cells).T
        # The block's values, with the cell axis leading so that the solve sees
        # one right-hand side per channel.
        block = im.movedim(values[(Ellipsis,) + tuple(index)], -1, 0)
        # One right-hand side per channel, which is what the two-dimensional
        # right-hand side immlib's ``lstsq`` asks for amounts to.
        got = im.lstsq(design, im.reshape(block, (len(cells), -1)))[0][constant]
        got_all.append(im.reshape(got, channels))
        drawn_cells.append(index)
    # Every cell of a position's block enters its fit: there is no kernel
    # weight to exclude one. The cell axis leads and the position axis is last,
    # so the active vector marks every position.
    drawn = ([] if not drawn_cells else [
        (tuple(stack(drawn_cells, axis=-1)), ones(q, dtype=bool))])
    return (im.mag(im.stack(got_all, axis=-1)), drawn)


def _convolve_cells(values, parts, shape, kernel, start, count, border,
                   normalize=False, /):
    '''Blends a grid property with a separable kernel across the cells around
    each position.

    The kernel is one-dimensional and applied along each axis in turn, which is
    what "separable" means: a position's weight for a cell is the product of its
    one-dimensional weights along the axes, and the result is the sum over the
    ``count**D`` cells of the stencil. A position near an edge straddles cells
    that do not exist, and what stands in for them is the ``border`` extension's
    business --- two stencil offsets may even name the same real cell, which is
    why the terms are added rather than assigned.

    Parameters
    ----------
    values : array-like
        The property's values, with its channel dimensions leading.
    parts : sequence of array-like
        The index-space position along each axis, as a length-``Q`` vector.
    shape : tuple of int
        The grid's extent.
    kernel : callable
        The one-dimensional kernel, taking distances.
    start : int
        The offset of the stencil's lowest cell from the position's own.
    count : int
        How many cells the stencil has.
    border : str
        One of ``euclib.abc.BORDER_EXTENSIONS``.
    normalize : bool, optional
        Whether to divide each position's result by the sum of its weights. A
        kernel whose weights sum to one --- which is every polynomial kernel and
        every B-spline, the latter by its prefilter --- needs this no more than
        the weights do; an approximation to the sinc does.

    Returns
    -------
    res : array-like
        The values, one per position, with the channel dimensions leading. A
        tensor argument gives a tensor.
    drawn : list of ``(indices, active)`` pairs
        The cell indices the result draws on, as one index array per axis, and
        the positions at which each cell's weight is nonzero.
    '''
    d = len(shape)
    q = parts[0].shape[0]
    base = []
    weights = []
    for (p, s) in zip(parts, shape):
        if s < 2:
            # A single-cell axis has nowhere to blend to.
            base.append(zeros(q, dtype=int))
            weights.append(ones((q, count)))
        else:
            # The lowest cell of the stencil, unclipped: a position near an edge
            # has cells past the end, and the extension is what decides which
            # real cells those are.
            # A plain array, by the same reasoning as `_nearest_cell`: the cell
            # is chosen, not measured.
            low = floor(im.to_array(p)).astype(int) + start
            base.append(low)
            offsets = arange(count)
            # Through immlib: the distance between a position and a stencil cell
            # is the one place the position enters, so a tensor position has to
            # stay a tensor here. A plain subtraction would reach numpy's
            # reflected operator and convert it.
            weights.append(kernel(im.subtract(
                p[:, None], low[:, None] + offsets[None, :])))
    # The two accumulators are started from the first term rather than from an
    # array of zeros: the values decide the backend, and allocating one that
    # follows them would mean reaching for their own arithmetic anyway. Every
    # step below goes through ``immlib.math``, whose operations select the
    # backend from their arguments --- so if the property's values are a torch
    # tensor and the weights are numpy, the mixture is promoted to torch and the
    # gradient with respect to the values survives.
    res = None
    total = None
    drawn = []
    for combo in product(range(count), repeat=d):
        weight = ones(q)
        idx = []
        for (ax, offset) in enumerate(combo):
            idx.append(_fold(base[ax] + offset, shape[ax], border))
            # Through immlib, which promotes: the kernel's weights may be a
            # quantity (they are built from the positions) and the accumulator is
            # a plain array, and a plain operator between the two stays in
            # whichever backend the left-hand side came from.
            weight = (im.multiply(weight, weights[ax][:, offset])
                      if shape[ax] >= 2 else weight)
        # A cell whose weight is zero must not contribute, or a missing value
        # there would poison the result through 0 * nan. The test is on the
        # weight being *zero* and not on its sign: a cubic kernel's weights are
        # negative on part of its stencil, and that is where its sharpness comes
        # from, so discarding them would quietly turn the method into a blurrier
        # one. The zero branch is built from the term's shape rather than by
        # scaling the term, which would remain nan where the value is missing;
        # `immlib` keeps it in the values' backend and units.
        term = im.multiply(values[(Ellipsis,) + tuple(idx)], weight)
        term = im.where(weight != 0, term, im.zeros_like(term))
        res = term if res is None else im.add(res, term)
        total = weight if total is None else im.add(total, weight)
        drawn.append((tuple(idx), to_array(im.not_equal(weight, 0),
                                           detach=True).astype(bool)))
    if normalize:
        # The weights of a normalized kernel sum to one at every position, so
        # dividing by their sum is what makes a constant field come back
        # constant. A position whose weights all vanish is left alone rather
        # than divided by zero.
        nonzero = im.not_equal(total, 0)
        safe = im.where(nonzero, total, im.add(im.multiply(total, 0.0), 1.0))
        res = im.where(nonzero, im.divide(res, safe), res)
    return (im.mag(res), drawn)


def _masked_corners(mask, corners, drawn, /):
    '''Marks the positions of a result that a mask poisons.

    Parameters
    ----------
    mask : array-like or None
        The property's mask, indexed by component.
    corners : numpy.ndarray
        The ``(K+1, Q)`` indices of the components the result could draw on.
    drawn : numpy.ndarray
        A ``(K+1, Q)`` boolean array marking the components it actually draws
        on.

    Returns
    -------
    numpy.ndarray or None
        A length-``Q`` boolean vector, or ``None`` when there is no mask.
    '''
    if mask is None:
        return None
    hit = asarray(mask).reshape(-1)[corners]
    return (hit & drawn).any(axis=0)


def _masked_grid(mask, drawn, /):
    '''Marks the positions of a grid result that a mask poisons.

    Parameters
    ----------
    mask : array-like or None
        The property's mask, with the grid's shape.
    drawn : list of ``(indices, active)`` pairs
        The cells each result draws on, one index array per axis with the cell
        axes leading and the position axis last, and the positions at which
        each cell's weight is nonzero. A cell that does not enter a position's
        blend does not poison it there.

    Returns
    -------
    numpy.ndarray or None
        A length-``Q`` boolean vector, or ``None`` when there is no mask.
    '''
    if mask is None:
        return None
    flat = asarray(mask).reshape(-1)
    missed = None
    for (idx, active) in drawn:
        at = ravel_multi_index([i.reshape(-1) for i in idx], asarray(mask).shape)
        hit = flat[at].reshape(asarray(idx[0]).shape) & active
        if hit.size == 0:
            continue
        # The cells are the leading axes; the last axis is the position.
        hit = hit.reshape(-1, hit.shape[-1]).any(axis=0)
        missed = hit if missed is None else (missed | hit)
    return missed


# Exports ####################################################################

#
# Quadratic and cubic interpolation
# --------------------------------
#
# Orders 0 and 1 are determined by one value per component: order 0 takes the
# nearest component's value, and order 1 blends the surrounding components'
# values linearly, which has a unique solution. Orders 2 and 3 do not. A
# quadratic or cubic field within a simplex is not determined by the values at
# its corners --- there are more coefficients than corners --- so a basis has to
# be chosen, and with it whether a Property must be able to carry derivative
# data alongside its values.
#
# What is built is the Bezier construction: the control values that make two
# elements agree on a shared face, which is a quadratic or a cubic's worth of
# the corners' data and no more. The schemes that go further are built too ---
# Clough-Tocher and Powell-Sabin for triangles, and Catmull-Rom for paths ---
# and are selected by ``_element_fit`` where the geometry supports them.
