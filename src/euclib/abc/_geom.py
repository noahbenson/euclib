# -*- coding: utf-8 -*-
###############################################################################
# euclib/abc/_geom.py
#
# AI-ASSISTANCE NOTICE
# This file was written with AI assistance and has not yet been carefully
# reviewed by a human. Verify behaviour against the tests.
'''The ``Geometry`` types: objects that occupy space.

A geometric object pairs a topology with the data that places it in space, and
with a set of user-defined properties attached to its coordinates or its
simplices.

The data that locates an object in space is its ``coords``. ``coords`` is not
always a coordinate matrix: its form is specific to each kind of geometry,
because it holds *whatever* the object needs to report where it lies. A simplex
geometry stores a ``(D, N)`` matrix of coordinates; a prism mesh stores a
``(2, D, N)`` array holding both of its surfaces; a grid stores the affine
matrix that maps its index space to global coordinates. Each concrete type
supplies its own validation for its own ``coords`` form, by redefining the
``proc_coords`` filter; the abstract base does not guess.

Properties come in two families. *Coordinate* properties attach a value to each
coordinate, and live in ``properties``. *Simplex* properties attach a value to
each simplex of a given order, and live in ``simplex_properties``, one entry per
simplex order. Both are lazy dictionaries (``pcollections.ldict``) mapping a
name to a ``Property``. Looking a property up returns the raw values, not the
``Property`` object; ``propinfo`` returns the ``Property``, which is where the
interpolation metadata lives.
'''

# Dependencies ###############################################################

from __future__ import annotations

from collections.abc import Mapping
from abc import abstractmethod

from numpy import asarray, concatenate, integer
from immlib import math as imath, to_array, to_tensor
from pcollections import holdlazy, ldict, lazy, llist

from .. import _init
from ._core import MetaObject, calc, normalize_backend, plantypeABC
from ..utils import (
    SpatialTree, closest_simplex, content_hash, face_weights, simplex_boxes,
    values_equal, simplex_measures)
from ._property import (
    INTERP_QUALITATIVE, INTERP_SUPPORTED, INTERP_SUPPORTED_GRID,
    INTERP_SUPPORTED_PRISM, INTERP_SUPPORTED_SEGMENT,
    INTERP_SUPPORTED_TETRAHEDRON, INTERP_SUPPORTED_TRIANGLE, Property, UNSET,
    _deferred_property, is_property)
from ._topo import Topology, SimplexTopology


# Normalization ##############################################################



def normalize_properties(properties, spatial_shape, /):
    '''Validates a mapping of names to ``Property`` objects.

    A value that is not a ``Property`` is wrapped in one, over the spatial
    shape the properties are being installed for. This is what lets a
    geometry's constructor and ``withprop`` accept the same thing: a caller who
    has an array and no opinion about the rest of the metadata should not have
    to construct the ``Property`` themselves to say so.

    Parameters
    ----------
    properties : mapping or None
        A mapping whose keys are property names and whose values are
        ``Property`` objects or values to wrap, or ``None`` for no properties.
    spatial_shape : tuple of int
        The spatial shape that every property must have.

    Returns
    -------
    pcollections.ldict
        The properties as a lazy dictionary.
    '''
    if properties is None:
        return ldict()
    if not isinstance(properties, Mapping):
        raise ValueError(
            f"properties must be a mapping or None; found {type(properties)}")
    res = {}
    for (name, prop) in properties.items():
        if not is_property(prop):
            prop = Property(prop, spatial_shape)
        if tuple(prop.spatial_shape) != tuple(spatial_shape):
            raise ValueError(
                f"property {name!r} has spatial shape {tuple(prop.spatial_shape)},"
                f" but must have {tuple(spatial_shape)}")
        res[name] = prop
    return ldict(res)



def _second_moment(coords, indices, /):
    '''The integral of ``x x^T`` over a mesh's elements, summed.

    A simplex's second moment has a closed form: with the corners as columns,
    ``V (sum_i v_i v_i^T + S S^T) / (n+1)(n+2)`` where ``S`` is the sum of the
    corners and ``n`` the simplex's order. The integral is additive, so summing
    over the elements gives the mesh's.

    Returns
    -------
    moment : numpy.ndarray
        A ``(D, D)`` matrix, ``D`` the space's dimension.
    measure : float
        The total measure: a volume, an area, or a length.
    '''
    from numpy import asarray, zeros
    from ..utils import simplex_measures
    coords = asarray(coords)
    indices = asarray(indices)
    (count, number) = indices.shape
    dim = coords.shape[0]
    if number == 0:
        return (zeros((dim, dim)), 0.0)
    ends = coords[:, indices]                          # (D, K+1, M)
    measures = asarray(simplex_measures(coords, indices))
    moment = zeros((dim, dim))
    for m in range(number):
        corners = ends[:, :, m]
        total = corners.sum(axis=1, keepdims=True)
        moment += measures[m] * (corners @ corners.T + total @ total.T) / (
            count * (count + 1))
    return (moment, float(measures.sum()))


def _carried_property(mesh, name, coords, /):
    '''One of a mesh's properties, interpolated onto new coordinates.

    Every coordinate of an intersection lies *inside* the mesh it was cut from
    --- each piece is a part of a tetrahedron --- so a property can be read at
    them, and the intersected mesh carries the same properties the original did.
    That is what lets a caller integrate a tetrahedral mesh's property over a
    voxel: the property has to come along.

    A module-level function and not a closure, because it is called from inside a
    `pcollections.lazy`, where nothing of the caller is in scope but what the
    lazy closed over.
    '''
    return mesh.prop(name, at=coords)

def supported_interp(topo, /):
    '''The interpolations that a geometry with a given topology can honour.

    A point cloud is the special case: its points have no interior, so there is
    no position *within* the cloud at which a value could be interpolated, and
    the only thing its local coordinate can say is which point is nearest.

    Otherwise the answer depends on the *element*, because the higher-order
    fits are built one dimension at a time. A segment is the first: a cubic
    through it is exactly determined by the values and slopes at its two ends,
    and a quadratic's free coefficient follows from the same slopes by least
    squares. A triangle and a tetrahedron build the Bezier construction, each
    spending the freedom its corners leave on reproducing quadratics.

    Parameters
    ----------
    topo : Topology
        The geometry's topology.

    Returns
    -------
    tuple of (str, int)
        The interpolation method and order pairs that are valid.
    '''
    order = getattr(topo, 'order', None)
    if order is None:
        # A grid has no simplices and so no order at all: its cells are the unit
        # boxes of an index space and its interpolation is a separable kernel.
        # Nothing else reports no order, so this is the grid's branch.
        return INTERP_SUPPORTED_GRID
    if order == 0:
        return (INTERP_QUALITATIVE,)
    if order == 1:
        return INTERP_SUPPORTED_SEGMENT
    # A prism mesh reports a triangle's order with a third local dimension; its
    # own interpolation is deferred, so it does not take the triangle's --- and
    # it must not fall through to the general set either, which claims the
    # higher orders. A prism gets its own, which is what the first order can do.
    local_dim = getattr(topo, 'local_dim', None)
    if order == 2 and local_dim == 2:
        return INTERP_SUPPORTED_TRIANGLE
    if order == 2 and local_dim == 3:
        return INTERP_SUPPORTED_PRISM
    if order == 3 and getattr(topo, 'local_dim', None) == 3:
        return INTERP_SUPPORTED_TETRAHEDRON
    return INTERP_SUPPORTED


def check_property_interp(prop, topo, supported=None, /):
    '''Checks that a geometry can honour a property's interpolation.

    The check happens when the property is attached to the geometry, so that a
    property the geometry cannot read fails where it was written rather than
    when it is first read. Only an interpolation the caller *asked* for is
    checked: a property that merely took the default is the geometry's business,
    and a geometry that cannot interpolate at all ignores it.

    Parameters
    ----------
    prop : Property
        The property being attached.
    topo : Topology
        The geometry's topology.
    supported : tuple or None, optional
        What the geometry can honour for this property, when that depends on the
        property and not only on the geometry --- which it does for a prism, a
        property carrying more elevations than the prism has surfaces being read
        through the stack of tetrahedra between them, which supports more than
        the surface does. The default, ``None``, asks the topology.

    Raises
    ------
    ValueError
        If the property asks for an interpolation the geometry cannot honour.
    '''
    interp = prop.interp
    if isinstance(interp, lazy):
        # Deferred, with the value it was inferred from. There is nothing to
        # check yet, and reading it here would compute a value that may never be
        # wanted. `interpolate` makes the same test when the property is read,
        # with the geometry in hand, so the refusal still happens --- on the read
        # rather than at construction.
        return
    if not prop.interp_specified:
        return
    if supported is None:
        supported = supported_interp(topo)
    if tuple(interp) not in supported:
        order = getattr(topo, 'order', None)
        why = ("a point cloud has no interior, so it can only report the"
               " nearest point's value" if order == 0
               else f"its topology has order {order}")
        raise ValueError(
            f"this geometry does not support the interpolation"
            f" {tuple(interp)}; it supports"
            f" {' and '.join(map(str, supported))} because {why}")


def as_query(coords, /):
    '''Returns coordinates as an array-like suitable for point location.

    Parameters
    ----------
    coords : array-like
        A ``(D, Q)`` matrix of positions, or anything convertible to one.

    Returns
    -------
    array-like
        The positions, as a NumPy array unless they were already array-like.
    '''
    return coords if hasattr(coords, 'shape') else asarray(coords)


#: The names a mapping may use to give global coordinates, in order. The order
#: is that of the axes, so a mapping names its own row of the matrix it becomes.
COORD_NAMES = ('x', 'y', 'z')


def as_coords(coords, /):
    '''Returns coordinates as a matrix, reading a mapping of axis names.

    The README allows a point or a collection of points to be given as a mapping
    rather than a matrix: the keys ``'x'``, ``'y'``, and ``'z'`` name the axes
    and the values give the coordinates along them, either one apiece for a
    single point or one array apiece for a collection. This is what turns such a
    mapping into the ``(D, N)`` matrix that the rest of the library works with,
    and it is the same conversion the ``at`` argument of ``prop`` uses.

    A value that is not a mapping is returned unchanged, so that a tensor, a
    quantity, a list, and a matrix all pass through to whatever conversion their
    own kind needs.

    Parameters
    ----------
    coords : object
        Coordinates, as a mapping of axis names or as anything else.

    Returns
    -------
    array-like or object
        A ``(D, N)`` matrix when ``coords`` is a mapping, and ``coords`` itself
        otherwise.

    Raises
    ------
    ValueError
        If a mapping names an axis outside ``'x'``, ``'y'``, and ``'z'``, or if
        it names none of them at all.
    '''
    if not isinstance(coords, Mapping):
        return coords
    unknown = sorted(k for k in coords if k not in COORD_NAMES)
    if unknown:
        raise ValueError(
            f"unrecognized coordinate names: {unknown}; expected a subset of"
            f" {COORD_NAMES}")
    named = [k for k in COORD_NAMES if k in coords]
    if not named:
        raise ValueError(
            f"a mapping of coordinates needs at least one of {COORD_NAMES}")
    values = asarray([coords[k] for k in named])
    # A mapping of scalars is one point, which needs the column dimension the
    # rest of the library reads positions along.
    return values.reshape(-1, 1) if values.ndim == 1 else values


def check_coordinfo(coords, topo, /, dims=(2, 3)):
    '''Validates a simplex geometry's coordinate matrix against its topology.

    Parameters
    ----------
    coords : array-like
        A validated ``(D, N)`` coordinate matrix.
    topo : SimplexTopology
        The geometry's topology.
    dims : sequence of int, optional
        The permitted numbers of spatial dimensions. The default is ``(2, 3)``.

    Returns
    -------
    dim : int
        The number of rows of ``coords``.
    coord_count : int
        The number of columns of ``coords``.

    Raises
    ------
    ValueError
        If the topology is not a simplex topology, if the coordinate matrix has
        a forbidden number of rows, or if its number of columns disagrees with
        the number of coordinates the topology declares.
    '''
    if not isinstance(topo, SimplexTopology):
        raise ValueError(
            f"topo must be a SimplexTopology; found {type(topo)}")
    (dim, count) = (int(coords.shape[0]), int(coords.shape[1]))
    if dim not in tuple(dims):
        raise ValueError(
            f"coords must have {len(tuple(dims))} rows chosen from {tuple(dims)}"
            f" (one per spatial dimension); found {dim}")
    if count != topo.coord_count:
        raise ValueError(
            f"coords has {count} coordinates, but the topology declares"
            f" {topo.coord_count}; pass a topo whose coord_count matches the"
            " matrix (extra coordinates require the topology to declare them)")
    return (dim, count)


def split_property_name(name, /):
    '''Splits a property name into an optional simplex order and a name.

    A property may be named either as a bare name, which refers to a coordinate
    property, or as a ``(order, name)`` pair, which refers to the property of
    the simplices of that order. ``Ellipsis`` or ``None`` in place of the order
    means the same as a bare name.

    Parameters
    ----------
    name : hashable or tuple
        The name to split.

    Returns
    -------
    order : int or None
        The simplex order, or ``None`` for a coordinate property.
    name : hashable
        The property's name.
    '''
    if isinstance(name, tuple) and len(name) == 2:
        (order, nm) = name
        if order is None or order is Ellipsis:
            return (None, nm)
        if isinstance(order, (int, integer)):
            return (int(order), nm)
    return (None, name)


# Geometry ###################################################################

class Geometry(MetaObject, metaclass=plantypeABC):
    '''The abstract base class of every geometric object.

    A geometry realizes a topology with data that places it in space, and
    carries properties attached to its coordinates. Subclasses define the form
    of ``coords`` that they accept by redefining ``proc_coords`` and
    ``proc_coordinfo``, and implement ``to_local`` and ``to_global``.

    Parameters
    ----------
    coords : array-like
        The data that places the object in space. Its form is specific to the
        kind of geometry; a simplex geometry, for example, takes a ``(D, N)``
        matrix of coordinates.
    topo : Topology
        The object's topology. The number of coordinates it declares must match
        the size of ``coords``.
    properties : mapping or None, optional
        Coordinate properties, mapping a name to a ``Property``. The default,
        ``None``, attaches none.
    backend : str or None, optional
        ``'numpy'``, ``'torch'``, or ``None`` (the default) to leave the data
        in whatever backend it already uses.

    Attributes
    ----------
    coords : array-like
        The validated coordinate payload.
    topo : Topology
        The object's topology.
    properties : pcollections.ldict
        The object's coordinate properties.
    backend : str or None
        The numeric backend of the object's data.
    dim : int
        The dimension of the space the object occupies.
    coord_count : int
        The number of coordinates the object has.
    property_shape : tuple of int
        The spatial shape that a coordinate property must have.
    '''

    def __init__(self, coords, topo, properties=None, backend=None,
                 metadata=None):
        self.coords = coords
        self.topo = topo
        self.properties = properties
        self.backend = backend
        self.metadata = metadata

    @calc('topo', lazy=False)
    def proc_topo(topo):
        '''Validates that the object's topology is a ``Topology``.

        Returns
        -------
        topo : Topology
            The topology.
        '''
        if not isinstance(topo, Topology):
            raise ValueError(
                f"topo must be a Topology; found {type(topo)}")
        return topo

    @calc('backend', lazy=False)
    def proc_backend(backend):
        '''Validates the object's backend.

        Returns
        -------
        backend : str or None
            ``'numpy'``, ``'torch'``, or ``None``.
        '''
        return normalize_backend(backend)

    @calc('coords', lazy=False)
    def proc_coords(coords, backend):
        '''Validates the object's coordinate payload.

        The form of ``coords`` is specific to each kind of geometry, so this
        filter must be redefined by every concrete geometry. The base
        implementation only reports that it has not been.

        Returns
        -------
        coords : array-like
            The validated payload.
        '''
        raise NotImplementedError(
            f"{type(coords).__name__}: this geometry does not define the form"
            " of its coords payload")

    @calc('dim', 'coord_count', lazy=False)
    def proc_coordinfo(coords, topo):
        '''Determines the object's dimension and coordinate count.

        Like ``proc_coords``, this must be redefined by every concrete
        geometry, because it depends on the form of the coordinate payload.

        Returns
        -------
        dim : int
            The dimension of the space the object occupies.
        coord_count : int
            The number of coordinates the object has.
        '''
        raise NotImplementedError(
            "this geometry does not define how to read its coords payload")

    @calc('property_shape', lazy=False)
    def proc_property_shape(coord_count):
        '''The spatial shape that a coordinate property must have.

        Returns
        -------
        property_shape : tuple of int
            ``(coord_count,)``.
        '''
        # A single-output calc may return its value or a one-tuple holding it,
        # so a tuple *value* needs either that wrapping or the dictionary form;
        # a bare tuple would be read as a sequence of outputs.
        return {'property_shape': (coord_count,)}

    @calc('_auto_properties')
    def proc_auto_properties(topo, coord_count):
        '''Properties that the geometry computes for itself.

        This is the hook through which derived quantities --- a mesh's simplex
        measures, for example --- reach ``properties``. The base geometry
        computes none.

        Returns
        -------
        _auto_properties : pcollections.ldict
            The computed properties, keyed by name.
        '''
        return ldict()

    @calc('properties', lazy=False)
    def proc_properties(properties, property_shape, topo, _auto_properties):
        '''Normalizes the object's coordinate properties.

        Computed properties are merged in first, so that a property the user
        supplied under the same name takes precedence.

        What is stored depends on what was given. A `pcollections.lazy` is
        *wrapped*, not read, so that a value which is expensive to compute is
        not computed merely by being attached. A `Property` whose spatial shape
        is this geometry\'s is kept: it was checked when it was built. Anything
        else is built and its `valid` read, so that a mistake in it is raised
        here rather than at some later read.

        So a value in this mapping is *either* a `Property` or a `lazy` that
        resolves to one, and a reader wanting the property itself resolves it
        with `pcollections.holdlazy`.

        Returns
        -------
        properties : pcollections.ldict
            The coordinate properties, some of them deferred.
        '''
        # The updates are *persistent*: `ldict.set` returns a new dictionary
        # that shares every entry it did not change, so a caller who altered one
        # property keeps the others identical rather than having them all
        # rebuilt --- and `withprop` alters one at a time.
        #
        # A property that is already a `Property` of the right shape is kept as
        # it is: it was checked when it was built, and replacing it with an
        # identical copy would break the sharing for no gain. Anything else is
        # built, and the constructor decides what that means --- a lazy value
        # stays lazy, an array is checked.
        out = ldict()
        for (name, prop) in _auto_properties.items():
            out = out.set(name, Property(prop, property_shape))
        # `holdlazy` rather than `items()`: reading a lazy dictionary
        # resolves its values, so `items()` would hand back the *built*
        # property and the deferral below would never be reached.
        for (name, prop) in holdlazy(properties or ldict()).items():
            if isinstance(prop, lazy):
                # Kept *deferred*, in the mapping rather than built: a field is
                # resolved on its way into every calc --- the plan evaluates its
                # arguments so that an upstream failure can be told from a local
                # one --- so a `lazy` cannot survive as a field. A *container* is
                # not evaluated, so the mapping is where one can live, and the
                # property is built when something reads it.
                # `_deferred_property` rather than `Property._build`: the lazy
                # yields whatever the caller deferred, and building from what it
                # *is* --- a property, whose metadata comes along --- needs that
                # resolved first. `_build` would receive the lazy itself.
                out = out.set(name, lazy(_deferred_property, prop,
                                         property_shape))
            elif isinstance(prop, Property):
                # Kept as it is, and trusted to have done its own checks --- they
                # are lazy, so they run on the read that asks for a field, and
                # repeating them here would ready the value.
                #
                # The one thing this geometry must check is that the property
                # belongs to it. The shape is the caller's and comparing it
                # readies nothing, so it is checked now.
                if tuple(prop.spatial_shape) != tuple(property_shape):
                    raise ValueError(
                        f"the property {name!r} has spatial shape"
                        f" {tuple(prop.spatial_shape)}, but this geometry's is"
                        f" {tuple(property_shape)}")
                out = out.set(name, prop)
            else:
                # Built, and nothing more. What the *value* is checked against
                # is the property's own business, and a property is validated
                # lazily --- so the checks belong to the read that asks for a
                # field, not to the attachment. A caller who wants them sooner
                # asks sooner: `withprop(validate=True)`.
                #
                # The one check this geometry owes is above, on the shape, and it
                # is the one it can make without reading the value.
                out = out.set(name, Property(prop, property_shape))
        return out

    @abstractmethod
    def to_local(self, coords, /):
        '''Expresses global coordinates in this object's local coordinates.

        Parameters
        ----------
        coords : array-like
            Global coordinates.

        Returns
        -------
        LocMixin
            The local coordinates of the given positions.
        '''

    @abstractmethod
    def to_global(self, locs, /):
        '''Expresses local coordinates as global coordinates.

        Parameters
        ----------
        locs : LocMixin, mapping, or sequence
            Local coordinates.

        Returns
        -------
        array-like
            The global coordinates of the given positions.
        '''

    # Transforming ##########################################################

    def _transformed_coords(self, transform, /):
        '''Returns this geometry's coordinate payload transformed.

        The base implementation transforms a ``(D, N)`` coordinate matrix. A
        geometry whose payload has another form --- a grid, whose payload is an
        affine matrix --- overrides this.
        '''
        return transform.apply(self.coords)

    def transformed(self, transform, /):
        '''Returns a copy of the object with its coordinates transformed.

        Parameters
        ----------
        transform : Transform
            The transformation to apply to the object's coordinates.

        Returns
        -------
        Geometry
            A copy of the object located by the transformed coordinates. Its
            properties are carried over unchanged, because they are attached to
            the object's components rather than to positions in space.
        '''
        if not hasattr(transform, 'apply'):
            raise TypeError(
                f"expected a Transform; found {type(transform)}")
        return self.copy(coords=self._transformed_coords(transform))

    # Properties #############################################################

    def _prop_for(self, name, order, /):
        '''Returns the ``Property`` named ``name``, optionally by simplex order.

        Parameters
        ----------
        name : hashable
            The property's name.
        order : int or None
            The simplex order, or ``None`` for a coordinate property.

        Returns
        -------
        Property
            The property.

        Raises
        ------
        KeyError
            If no such property exists.
        IndexError
            If the simplex order is out of range.
        '''
        if order is not None:
            raise IndexError(
                f"{type(self).__name__} has no simplex properties, so order"
                f" {order} is not valid")
        props = self.properties
        if name not in props:
            raise KeyError(f"no such property: {name!r}{self._order_hint(name)}")
        return props[name]

    def _order_hint(self, name, /):
        '''A sentence naming the simplex order a bare name lives under.

        A property of a mesh's triangles is named by the pair ``(order, name)``
        rather than by ``name``, and a geometry computes some of its own under
        names a caller would naturally reach for unqualified --- a mesh's
        ``'surface_area'``, a path's ``'length'``. Asking for the name alone is
        asking for a *coordinate* property, which is a different thing that may
        not exist; this says where the name does live when the object has it,
        rather than only that the name was not found.

        Returns
        -------
        str
            A sentence to append to an error message, or the empty string.
        '''
        order = getattr(self, 'order', None)
        if order is None:
            return ''
        for k in range(order + 1):
            if name in self.simplex_properties[k]:
                return (f"; {name!r} is a property of this object's"
                        f" {k}-dimensional simplices, which is asked for as"
                        f" {(k, name)!r}")
        return ''

    def _prop_value(self, name, order, rest, /):
        '''Returns a property's values, restricted to ``rest`` if given.'''
        prop = self._prop_for(name, order)
        # This is the read that validates the property. A property is validated
        # lazily, so nothing has checked it yet, and the values it holds mean
        # nothing unless it fits the geometry it was attached to --- a value of
        # the wrong shape would otherwise be handed back as though it were
        # right. `valid` is a lazy field, so a property already read pays
        # nothing here.
        prop.valid
        val = prop.value
        return val[(Ellipsis,) + tuple(rest)] if rest else val

    def propinfo(self, name, /):
        '''Returns the ``Property`` object for a property.

        Use this to reach a property's metadata; looking a property up with
        ``self[...]`` or ``prop`` returns only its values.

        Parameters
        ----------
        name : hashable or tuple
            The property's name, optionally as a ``(order, name)`` pair.

        Returns
        -------
        Property
            The property.
        '''
        (order, pname) = split_property_name(name)
        return self._prop_for(pname, order)

    def __getitem__(self, index):
        '''Returns the values of a property, or of several.

        The index may be a bare property name (``geom['flux']``), a
        ``(order, name)`` pair naming a simplex property (``geom[2, 'flux']``),
        a sequence of names returning a tuple of values (``geom[['a', 'b']]``),
        or a name followed by indices applied to the value's spatial dimensions
        (``geom['flux', mask]``).

        A leading ``Ellipsis`` is ignored, so ``geom[..., 'flux']`` is
        ``geom['flux']``: the order is optional and may be passed as
        ``Ellipsis`` to say that it is not the simplex order being named.
        '''
        ordered = index if isinstance(index, tuple) else (index,)
        if len(ordered) == 0:
            raise IndexError("empty property index")
        # An Ellipsis in the order's place says only that an order is not
        # being given, so it is dropped, as the README describes.
        if ordered[0] is Ellipsis and len(ordered) > 1:
            ordered = ordered[1:]
        first = ordered[0]
        # Several names at once, as in geom[['a', 'b']].
        if isinstance(first, list):
            return tuple(self[(n,) + tuple(ordered[1:])] for n in first)
        # A (order, name) pair, or a bare name.
        if isinstance(first, (int, integer)) or first is None:
            if len(ordered) < 2:
                raise IndexError(
                    "a simplex property index needs both an order and a name")
            order = None if first is None else int(first)
            return self._prop_value(ordered[1], order, ordered[2:])
        return self._prop_value(first, None, ordered[1:])

    def __setitem__(self, index, value):
        '''Refuses item assignment, and says what to do instead.

        A geometry is immutable: adding or replacing a property produces a
        copy, so ``geom['v'] = values`` is a mistake rather than a mutation.
        The two things a caller might have meant are named here, because the
        message is the only thing that distinguishes them --- ``withprop``
        returns an edited copy, and a *transient* geometry, whose plan fields
        may be assigned in place, is edited by attribute rather than by item.
        '''
        raise TypeError(
            f"a {type(self).__name__} is immutable, so its properties cannot be"
            f" assigned by item. Use withprop({index!r}, values) for an edited"
            " copy; a transient from transient() is edited in place by"
            " assigning to its fields, as in t.coords = ...")


    def prop(self, property, /, at=UNSET, **kw):
        '''Extracts a property's values, interpolating them if asked to.

        With no ``at`` argument, this returns the property's values as they are
        stored. Given a boolean mask or a sequence of integer indices, it
        returns the values at those components. Given a matrix of global
        positions, or local coordinates supplied as a ``Loc`` or a mapping, it
        interpolates the property at those positions according to the
        property's metadata.

        Only coordinate properties can be interpolated; a property attached to
        simplices is read with ``self[order, name]``.

        Parameters
        ----------
        property : hashable
            The property's name.
        at : Ellipsis, array-like, or None, optional
            Where to extract the property. The default, ``Ellipsis``, returns
            the whole property.
        **kw
            Metadata that overrides the property's own: ``order``, ``extrap``,
            ``null``, and ``mask``.

        Returns
        -------
        array-like
            The property's values.
        '''
        if at is UNSET:
            at = Ellipsis
        (order, pname) = split_property_name(property)
        if order is not None:
            raise ValueError(
                f"prop reads coordinate properties; the simplex property"
                f" ({order}, {pname!r}) is read with geom[{order}, {pname!r}]")
        if at is Ellipsis or at is None:
            return self[pname]
        if isinstance(at, bool) or _is_boolean_mask(at):
            return self[pname, at]
        if isinstance(at, (list, tuple)) and all(
                isinstance(a, (int, integer)) for a in at):
            return self[pname, list(at)]
        # Imported here rather than at module scope: the interpolation engine
        # is a concrete-type concern, and euclib.abc must not import
        # euclib.types.
        from ..types._interp import interpolate
        return interpolate(self, self._prop_for(pname, None), at,
                           name=pname, **kw)

    def propgrad(self, property, /, at=UNSET, **kw):
        '''Extracts the gradient of a property's interpolated field.

        The gradient is of the same field ``prop`` returns: the derivative of
        whatever fit the property's interpolation asks for, in the geometry's
        own coordinates. Below the linear order the field is piecewise constant
        --- a point cloud's, or one read with ``'nearest'`` --- so its gradient
        is zero between the regions where it steps.

        Only coordinate properties are interpolated, as for ``prop``, and only a
        simplex geometry has an element-wise derivative to report: a grid's
        interpolation is a separable kernel and a prism's property is read
        through its stack of tetrahedra, so neither has one.

        Parameters
        ----------
        property : hashable
            The property's name.
        at : Ellipsis, array-like, or None, optional
            Where to read the gradient. The default, ``Ellipsis``, reads it at
            the geometry's own coordinates; a matrix of global positions, or
            local coordinates supplied as a ``Loc`` or a mapping, reads it
            there.
        **kw
            Passed to the interpolation, as for ``prop``.

        Returns
        -------
        numpy.ndarray
            The gradient, shaped ``(C..., D, Q)``: the property's channel
            dimensions, the dimension of the space, and one gradient per
            position.
        '''
        from ..types._interp import interpolate_gradient
        (order, pname) = split_property_name(property)
        prop = self._prop_for(pname, order)
        if at is UNSET or at is None:
            at = self.coords
        return interpolate_gradient(self, prop, at, name=pname, **kw)

    def prophess(self, property, /, at=UNSET, **kw):
        '''Extracts the hessian of a property's interpolated field.

        The hessian is of the same field ``prop`` returns, and is zero below the
        quadratic order: a linear field's second derivative vanishes and a
        piecewise-constant one has no derivative at all. It is the derivative of
        ``propgrad``, on the same terms.

        Parameters
        ----------
        property : hashable
            The property's name.
        at : Ellipsis, array-like, or None, optional
            Where to read it, as for ``propgrad``.
        **kw
            Passed to the interpolation, as for ``prop``.

        Returns
        -------
        numpy.ndarray
            The hessian, shaped ``(C..., D, D, Q)``: the property's channel
            dimensions, the two derivative axes, and one hessian per position.
        '''
        from ..types._interp import interpolate_hessian
        (order, pname) = split_property_name(property)
        prop = self._prop_for(pname, order)
        if at is UNSET or at is None:
            at = self.coords
        return interpolate_hessian(self, prop, at, name=pname, **kw)

    # Updating ##############################################################

    @calc('centroid')
    def proc_centroid(coords, topo):
        '''The centre of the measure each simplex carries.

        A volume, an area or a length, summed over the elements and weighted by
        where each one is, the weight being its own measure.

        Returns
        -------
        centroid : numpy.ndarray
            A length-``D`` vector.
        '''
        if not hasattr(topo, 'indices') or len(getattr(coords, 'shape', ())) != 2:
            raise NotImplementedError(
                "this geometry has no simplices to measure, so its measure is"
                " not centred anywhere; a grid's cells are boxes and its"
                " centroid is a separate computation")
        from numpy import asarray, zeros
        from ..utils import simplex_measures
        coords = asarray(coords)
        indices = topo.indices
        if indices.shape[1] == 0:
            return zeros(coords.shape[0])
        measures = asarray(simplex_measures(coords, indices))
        total = float(measures.sum())
        if total == 0.0:
            return zeros(coords.shape[0])
        centres = coords[:, indices].mean(axis=1)          # (D, M)
        return (centres * measures[None, :]).sum(axis=1) / total

    @calc('inertia')
    def proc_inertia(coords, topo):
        '''The inertia tensor about the centroid, for unit density.

        ``I = tr(M) 1 - M`` where ``M`` is the second moment of the elements
        about their common centroid. A volume mesh gives the inertia of the
        solid it encloses, a triangle mesh that of a shell with that surface,
        and a path that of a wire --- the difference being what each simplex's
        measure is.

        Returns
        -------
        inertia : numpy.ndarray
            A ``(D, D)`` matrix.
        '''
        if not hasattr(topo, 'indices') or len(getattr(coords, 'shape', ())) != 2:
            raise NotImplementedError(
                "this geometry has no simplices to measure, so its inertia is"
                " not a sum over elements; a grid's cells are boxes and its"
                " inertia is a separate computation")
        from numpy import asarray, eye, zeros
        from ..utils import simplex_measures
        coords = asarray(coords)
        indices = topo.indices
        dim = coords.shape[0]
        (moment, total) = _second_moment(coords, indices)
        if total == 0.0:
            return zeros((dim, dim))
        centre = (coords[:, indices].mean(axis=1) * asarray(
            simplex_measures(coords, indices))[None, :]).sum(axis=1) / total
        shifted = moment - total * centre[:, None] @ centre[None, :]
        return eye(dim) * shifted.trace() - shifted

    def _prop_container(self, order, /):
        '''The mapping of properties for a given order.'''
        if order is not None:
            raise IndexError(
                f"{type(self).__name__} has no simplex properties")
        return self.properties

    def _install_props(self, order, props, /):
        '''Returns the ``copy`` keyword that installs a set of properties.

        Parameters
        ----------
        order : int or None
            The simplex order whose properties are being replaced, or ``None``
            for the coordinate properties.
        props : mapping
            The complete new set of properties for that order.

        Returns
        -------
        dict
            Keyword arguments for ``copy``.
        '''
        if order is not None:
            raise IndexError(
                f"{type(self).__name__} has no simplex properties")
        return {'properties': ldict(props)}

    def _props_updated(self, order, changes, /):
        '''Returns the ``copy`` keyword that merges properties into an order.

        A *persistent* update: `ldict.set` returns a new dictionary sharing every
        entry it did not change, so changing one property leaves the others
        identical rather than rebuilding them. `withprop` changes one at a time,
        and this is what keeps the rest of a mesh's properties shared with the
        mesh it was copied from --- along with everything they have cached.
        '''
        props = self._prop_container(order)
        for (name, prop) in changes.items():
            props = props.set(name, prop)
        return self._install_props(order, props)

    def withprop(self, name=UNSET, values=UNSET, gradient=None,
                 validate=None, **meta):
        '''Returns a copy of the object with a property added or altered.

        Given values, the property is created (or replaced) with the supplied
        metadata. Given only metadata --- that is, with no values --- an
        existing property's metadata is updated and its values are left alone.

        The name comes first and the values second, and both may be given by
        keyword. The remaining keywords are the property's *metadata*, which is
        to say its interpolation, mask, and the rest of what ``Property``
        takes --- so a keyword that names a property rather than a piece of
        metadata will be read as metadata, and the metadata keywords are not
        where a value goes.

        A property is validated lazily: its fields are computed when they are
        read, so a value that is deferred is not readied by attaching it. Pass
        ``validate=True`` to check it here instead.

        A gradient is data rather than metadata, and is given as its own
        argument. Either may be supplied with the values or on its own,
        which is what attaches derivative data to a property that already has
        values: the interpolation methods above linear need it, and estimate it
        from the values when it is absent.

        Parameters
        ----------
        name : hashable or tuple
            The property's name, optionally as a ``(order, name)`` pair.
        values : array-like or Ellipsis, optional
            The property's new values. The default, ``Ellipsis``, keeps the
            existing values and updates only the metadata.
        gradient : array-like or None, optional
            The gradient of the values, shaped ``(C..., D, N)``. The default,
            ``None``, attaches none: a property's derivative data describes its
            values, so replacing the values replaces the derivatives with them,
            and a fit that needs one and is given none estimates it.
        validate : bool or None, optional
            Whether to check the property before it is attached. The default,
            ``None``, decides from the values: a `Property` has done its own
            checks and a `lazy` value is not readied in order to run them, so
            neither is checked here, while a value that is already here is
            checked, since nothing has to be readied to check it. ``True``
            checks before attaching, whatever the values --- reading the
            property's ``valid`` field, which readies a deferred value, that
            being what asking for the checks means --- so a mistake stops the
            attachment rather than surfacing at the first read. ``False`` leaves
            the checks to that read.
            
            A geometry always checks that the property's spatial shape is its
            own, whatever this is: the shape is supplied rather than read, so
            the check readies nothing.
        **meta
            Metadata for the property, named as in ``Property``.

        Returns
        -------
        Geometry
            A copy of the object with the property set.
        '''
        if name is UNSET:
            if values is not UNSET or not meta:
                raise TypeError(
                    "withprop needs the property's name; it comes before the"
                    " values, as in withprop('height', values).")
            raise TypeError(
                "withprop needs the property's name as its first argument; the"
                f" keyword arguments {sorted(meta)} are the property's"
                " metadata. Write withprop('height', values) rather than"
                " withprop(height=values).")
        (order, pname) = split_property_name(name)
        container = self._prop_container(order)
        existing = container.get(pname, None)
        if values is UNSET:
            if existing is None:
                # The likeliest reason to arrive here with keywords in hand is
                # that the caller meant one of them to be the values.
                hint = ("" if not meta else
                        f" The keyword arguments {sorted(meta)} were read as"
                        " metadata; values must be given separately, as in"
                        f" withprop({pname!r}, values).")
                raise KeyError(
                    f"cannot update the metadata of {pname!r}: no such"
                    f" property; supply values to create it.{hint}")
            changes = dict(meta)
            if gradient is not None:
                changes['gradient'] = gradient
            # `copy` rather than `withmeta`, because a gradient is data and
            # `withmeta` accepts only metadata fields. Both validate what they
            # are given the same way.
            new = existing.copy(**changes) if changes else existing
        elif isinstance(values, lazy):
            # Deferred, metadata and all: a `Property` cannot carry a lazy ---
            # its value is a field, and the plan resolves every field --- so the
            # property itself is deferred and built when something reads it.
            # `Property._build` is what does that, with the checks the filter
            # would otherwise run here.
            new = lazy(Property._build, values, self._prop_spatial_shape(order),
                       gradient=gradient, **meta)
        else:
            # A value that is here, and built; `_build` is what both branches
            # use, the lazy one deferring it and this one running it --- which is
            # the whole difference between them.
            new = Property._build(values, self._prop_spatial_shape(order),
                                  gradient=gradient, **meta)
        # Whether the property is checked here, before it is attached.
        #
        # The default follows the policy, and is the reason it is `None` rather
        # than a bool: a `Property` has done its own checks, and a deferred value
        # is not readied in order to run them, so neither is checked here --- but
        # a value that is already here is, since nothing has to be readied to
        # check it. A metadata-only update is not a new value, so it is left to
        # the read that asks.
        #
        # `True` and `False` override that and mean what they say: checked before
        # the attachment, or not checked until a read asks. Checking a deferred
        # value readies it, which is what asking for the checks means.
        if validate is None:
            validate = (values is not UNSET
                        and not isinstance(values, (Property, lazy)))
        if validate:
            if isinstance(new, lazy):
                new = new()
            new.valid
            # What this geometry can honour may depend on the property and not
            # only on the geometry: a prism reads a property with more
            # elevations than it has surfaces through the stack of tetrahedra
            # between them, and the stack supports more than the surface does.
            from ..types._interp import _reads_through_a_stack
            supported = supported_interp(
                self.topo.tettopo if _reads_through_a_stack(self, pname)
                else self.topo)
            check_property_interp(new, self.topo, supported)
        return self.copy(**self._props_updated(order, {pname: new}))

    def dropprop(self, name=UNSET, error=False):
        '''Returns a copy of the object without a property.

        A property that is not there is not a failure unless ``error`` says so,
        which is what ``pcollections.pdict.drop`` does: without it a missing
        name returns the object itself rather than a copy, there being nothing
        to change.

        Parameters
        ----------
        name : hashable or tuple
            The property's name, optionally as a ``(order, name)`` pair.
        error : bool, optional
            Whether to raise when there is no such property. The default,
            ``False``, returns the object unchanged.

        Returns
        -------
        Geometry
            A copy of the object without the property, or the object itself
            when it has no such property and ``error`` is false.

        Raises
        ------
        KeyError
            If ``error`` is true and the object has no such property.
        '''
        if name is UNSET:
            raise TypeError(
                "dropprop needs the property's name, as its first argument or"
                " by keyword.")
        (order, pname) = split_property_name(name)
        container = self._prop_container(order)
        if pname not in container:
            if error:
                raise KeyError(
                    f"no such property: {pname!r}{self._order_hint(pname)}")
            return self
        props = dict(container)
        del props[pname]
        return self.copy(**self._install_props(order, props))

    def _prop_spatial_shape(self, order, /):
        '''The spatial shape a property of a given order must have.'''
        if order is not None:
            raise IndexError(
                f"{type(self).__name__} has no simplex properties")
        return self.property_shape

    # Comparison ############################################################

    def _eq_data(self, /):
        '''The data that participates in equality.

        Properties are plan outputs and do not take part in equality; only the
        topology and the coordinate payload identify a geometry.
        '''
        return (self.topo, self.coords)

    def __eq__(self, other):
        if type(other) is not type(self):
            return NotImplemented
        (at, ac) = self._eq_data()
        (bt, bc) = other._eq_data()
        return at == bt and values_equal(ac, bc)

    def __ne__(self, other):
        res = self.__eq__(other)
        return res if res is NotImplemented else not res

    def __hash__(self):
        (topo, coords) = self._eq_data()
        return hash((type(self), topo, content_hash(coords)))


# Simplex Geometry ###########################################################

class SimplexGeometry(Geometry):
    '''The abstract base class of geometries made of simplices.

    A simplex geometry's coordinates are a ``(D, N)`` matrix, and its simplices
    are the columns of its topology's ``indices`` matrix. Its coordinate
    properties have one value per column of ``coords``; its simplex properties
    have one value per simplex of the order they belong to.

    Parameters
    ----------
    coords : array-like
        A ``(D, N)`` matrix of coordinates, where ``D`` is 2 or 3 and ``N`` is
        the number of coordinates.
    topo : SimplexTopology
        The object's topology.
    properties : mapping or None, optional
        Coordinate properties. The default, ``None``, attaches none.
    backend : str or None, optional
        The numeric backend. The default, ``None``, leaves the data as it is.
    simplex_properties : sequence or None, optional
        Properties of the simplices, as a sequence with one entry per simplex
        order, from 0 through the topology's order. Each entry is a mapping of
        names to ``Property`` objects, or ``None`` for none. The default,
        ``None``, attaches none.

    Attributes
    ----------
    order : int
        The dimension of the primary simplices.
    vertex_mask : numpy.ndarray
        A boolean mask over the coordinates marking those the topology uses.
    vertex_count : int
        The number of coordinates the topology uses.
    simplex_count : pcollections.llist
        The number of simplices at each order.
    simplex_properties : pcollections.llist
        One lazy dictionary of properties per simplex order.
    '''

    def __init__(self, coords, topo, properties=None, backend=None,
                 simplex_properties=None, metadata=None):
        self.coords = coords
        self.topo = topo
        self.properties = properties
        self.backend = backend
        self.simplex_properties = simplex_properties
        self.metadata = metadata

    def to_local(self, coords, /):
        '''Locates positions within the object.

        Parameters
        ----------
        coords : array-like
            A ``(D, Q)`` matrix of positions.

        Returns
        -------
        LocMixin
            The simplex containing or nearest each position, and that position's
            barycentric weights within it.
        '''
        query = as_query(coords)
        # Which simplex is nearest is a comparison, so it detaches; the weights
        # within the chosen simplex are the continuous part.
        (index, _) = closest_simplex(self.coords, self.topo.indices, query,
                                     self.spatial_index)
        weight = face_weights(self.coords[:, self.topo.indices[:, index]],
                              query)
        return self.topo.Loc(index, weight)

    @calc('coords', lazy=False)
    def proc_coords(coords, backend):
        '''Validates a coordinate matrix and converts it to the backend.

        Returns
        -------
        coords : array-like
            A ``(D, N)`` coordinate matrix, with ``D`` equal to 2 or 3.
        '''
        # A mapping of axis names becomes the matrix it stands for, as the
        # README allows; anything else is already in the form the backend
        # conversion below expects.
        coords = as_coords(coords)
        # Coordinate data must end up array-like, whatever was passed. When no
        # backend is requested, anything that is already array-like is left
        # alone, so that a tensor stays a tensor and a quantity keeps its
        # units; anything else is converted to a NumPy array.
        if backend == 'torch':
            res = to_tensor(coords)
        elif backend == 'numpy' or not hasattr(coords, 'shape'):
            res = to_array(coords, detach=True)
        else:
            res = coords
        sh = tuple(res.shape)
        if len(sh) != 2:
            raise ValueError(
                f"coords must be a (D, N) matrix; found {len(sh)} dimensions")
        if sh[0] not in (2, 3):
            raise ValueError(
                f"coords must have 2 or 3 rows (one per spatial dimension);"
                f" found {sh[0]}")
        return res

    @calc('dim', 'coord_count', lazy=False)
    def proc_coordinfo(coords, topo):
        '''Determines the dimension and coordinate count of the matrix.

        Returns
        -------
        dim : int
            The number of rows of ``coords``.
        coord_count : int
            The number of columns of ``coords``.
        '''
        return check_coordinfo(coords, topo)

    @calc('order', lazy=False)
    def proc_order(topo):
        '''The order of the geometry's primary simplices.

        The order belongs to the topology, not to the coordinates: a point
        cloud has simplices of order 0 while its coordinates may still be
        2- or 3-dimensional.

        Returns
        -------
        order : int
            The topology's simplex order.
        '''
        return topo.order

    @calc('vertex_mask')
    def proc_vertex_mask(topo):
        '''The coordinates that the topology uses.

        Returns
        -------
        vertex_mask : numpy.ndarray
            A boolean array of length ``coord_count``.
        '''
        return topo.vertex_mask

    @calc('vertex_count')
    def proc_vertex_count(topo):
        '''The number of coordinates that the topology uses.

        Returns
        -------
        vertex_count : int
            The number of used coordinates.
        '''
        return topo.vertex_count

    @calc('simplex_count')
    def proc_simplex_count(topo):
        '''The number of simplices at each order.

        Returns
        -------
        simplex_count : pcollections.llist
            The simplex counts, indexed by order.
        '''
        return topo.simplex_count

    @calc('interp_data')
    def proc_interp_data(properties, coords, topo):
        '''The data interpolation needs, worked out from the geometry alone.

        Nothing here depends on any *property*: it is all a function of the
        coordinates and the topology, so a property being added or changed does
        not touch it, and no entry has to name a property to be found. The
        entries are the operators the interpolation methods apply to a
        property's values.

        The reason an operator is the right thing to keep, rather than the
        result of applying one: everything an estimate does that is *not* linear
        in the values --- which stencil each coordinate settles on, the
        directions that stencil spans, whether the polynomial is determined by
        it and at what degree --- is a property of the mesh and not of the
        values. What remains *is* linear, so the estimate is one sparse matrix
        applied to the values, and it is the same matrix for every property and
        every call. Measured: the estimate is linear in the values to 1e-13.

        Returns
        -------
        interp_data : pcollections.ldict
            A dictionary of the geometry's own interpolation data, whose values
            are computed when a method first asks for one and at most once each.
        '''
        # Imported here rather than at the top of the module: the types layer is
        # built on this one, so this module cannot import it at module scope.
        from ..types._interp import _gradient_operator, _neighbours
        from ..types._ct import edge_mean, edge_operator
        if topo.order == 0:
            # A point cloud has no simplices to fit anything through, so it has
            # no interpolation data. Answering with none rather than failing: it
            # has no *edges* either, and asking for the second of the simplices
            # its corners imply raises. Nothing reached this before because
            # nothing read `interp_data` on a point cloud --- the order-0
            # methods need no fit, and only a higher-order one asks.
            return ldict()
        count = coords.shape[1]
        edges = asarray(topo.simplices[1])
        entries = {
            # The adjacency of the mesh, which every estimate reads and which
            # is the same for every property.
            'neighbours': lazy(_neighbours, edges, count),
        }
        # One gradient operator per order, and they are the whole of what an
        # estimate costs: applying one is a sparse matrix product, so the
        # seconds an estimate used to take per call are paid once per mesh.
        for order in (2, 3):
            entries[f'gradient_{order}'] = lazy(
                _gradient_operator, coords, edges, order)
        # The Clough-Tocher element needs a number that belongs to an *edge* and
        # not to a coordinate, and it is estimated from the triangles sharing
        # the edge. That estimate is linear too, in the values and the gradients
        # the fit is using --- the gradients are an input, since a property may
        # supply its own and one that is given is not a function of the values.
        indices = asarray(topo.indices)
        if indices.shape[0] == 3:
            entries['edge_data'] = lazy(edge_operator, coords, indices)
            # The *averaging* alone, which a tensor's coordinates need: the
            # datum is then computed from them on every call rather than applied
            # as one cached product. It cannot be cached with its graph --- a
            # second `backward` through a cached graph fails unless every caller
            # passes `retain_graph`, which this library cannot ask of one --- and
            # rebuilding the whole operator per call was 2.2 seconds before it
            # was batched and about 45 ms now. Building the datum from
            # `triangle_blocks_many` and this, which is 11 ms and a sparse
            # product, is what the tensor path does.
            entries['edge_mean'] = lazy(edge_mean, coords, indices)
        return ldict(entries)

    @calc('spatial_index')
    def proc_spatial_index(coords, topo):
        '''A spatial index over this geometry's simplices, where one would pay.

        The searches that locate a position examine the simplices near it.
        Below a few hundred simplices there are few enough that examining them
        all, vectorized, is faster than the bookkeeping a subdivided search
        needs; above that the index divides the work by a factor that grows
        with the mesh. The threshold is
        ``euclib._init.spatial_index_min_items``.

        Returns
        -------
        spatial_index : SpatialTree or None
            An index over the simplices, or ``None`` when the geometry is too
            small for one to help.
        '''
        count = topo.simplex_count[topo.order]
        if count < _init.spatial_index_min_items:
            return None
        (centers, radii) = simplex_boxes(coords, topo.indices)
        return SpatialTree(centers, radii)

    @calc('vertices')
    def proc_vertices(coords, topo, properties, backend):
        '''This geometry\'s coordinates as a point cloud.

        A `VertexSet` over the same coordinates, with the same properties. It is
        what a caller reads a property through to get a *nearest* answer rather
        than the geometry\'s own rule: a point cloud has no interior, so its
        interpolation is forced to report the value at the nearest coordinate,
        where the geometry reports the value at the heaviest corner of the
        containing simplex. The same property read through the two gives both.

        The properties carry *verbatim* --- the values are the same array ---
        because the coordinates are the same coordinates. They are wrapped in a
        `lazy` so that a property whose own values are computed is not computed
        here merely to be handed on.

        A point cloud contains only its own points, so a position that is not
        one of them is *outside* it, and a read there reports the null unless
        extrapolation is asked for. That is deliberate rather than an oversight:
        ``extrap=0`` means the value at the nearest position of the object,
        which for a point cloud is the value already computed, so
        ``geom.vertices.prop(p, at=x, extrap=0)`` is how one asks for a *nearest*
        answer. The default stays the geometry\'s own rule --- the heaviest
        corner of the containing simplex --- and a caller who wants something
        else says so.

        Returns
        -------
        VertexSet
            The same coordinates, as a point cloud.
        '''
        from ..types import VertexSet
        # The properties are handed straight over: the coordinates are the
        # same array, so the values are too, and a `Property` is immutable
        # --- rebuilding each one around its own value would copy nothing and
        # cost a wrapper apiece.
        return VertexSet(coords, topo.vertices, backend=backend,
                      properties=properties)

    @calc('edges')
    def proc_edges(coords, topo, properties, backend):
        '''This geometry\'s edges, as a path.

        A `SegPath` over the same coordinates, with the same properties. Its
        simplices are the topology\'s edges --- already derived and already
        deduplicated, an interior edge belonging to two triangles being one
        edge. A geometry of order 0 has none, and asking raises.

        Reading a property through it gives a third rule: the heaviest corner of
        the containing *segment*, where the geometry gives the heaviest corner of
        its own simplex and `vertices` gives the nearest coordinate.

        The properties carry verbatim, as they do for `vertices`: the
        coordinates are the same coordinates.

        Returns
        -------
        SegPath
            The same coordinates, with the edges as its segments.
        '''
        from ..types import SegPath
        # The properties are handed straight over: the coordinates are the
        # same array, so the values are too, and a `Property` is immutable
        # --- rebuilding each one around its own value would copy nothing and
        # cost a wrapper apiece.
        return SegPath(coords, topo.edges, backend=backend,
                      properties=properties)

    @calc('triangles')
    def proc_triangles(coords, topo, properties, backend):
        '''This geometry\'s triangles, as a mesh.

        A `TriMesh` over the same coordinates, with the same properties. Its
        simplices are the topology\'s triangles --- for a triangle mesh, its own;
        for a tetrahedral mesh, all four faces of every tetrahedron, interior
        ones included.

        Reading a property through it gives the heaviest corner of the
        containing *triangle*, which is a different rule from the geometry\'s own
        and from `vertices` and `edges`.

        Returns
        -------
        TriMesh
            The same coordinates, with the triangles as its simplices.
        '''
        from ..types import TriMesh
        # The properties are handed straight over: the coordinates are the
        # same array, so the values are too, and a `Property` is immutable
        # --- rebuilding each one around its own value would copy nothing and
        # cost a wrapper apiece.
        return TriMesh(coords, topo.triangles, backend=backend,
                      properties=properties)

    @calc('bbox')
    def proc_bbox(coords, vertex_mask):
        '''The bounding box of the coordinates the topology uses.

        Coordinates that the topology does not reference are left out, so that
        a bounding box describes the object rather than the matrix that happens
        to hold it.

        Returns
        -------
        bbox : array-like
            A ``(D, 2)`` matrix whose first column is the minimum of each
            coordinate dimension and whose second column is the maximum.
        '''
        used = coords if vertex_mask is None else coords[(Ellipsis, vertex_mask)]
        # amin/amax are the plain reductions; imath.min/imath.max return the
        # value together with its index, as torch's do.
        return concatenate([imath.amin(used, axis=1)[:, None],
                            imath.amax(used, axis=1)[:, None]], axis=1)

    @calc('measures')
    def proc_measures(coords, topo):
        '''The extent of each primary simplex.

        A simplex's measure is its 0-dimensional extent: the length of a
        segment, the area of a triangle, or the volume of a tetrahedron.
        Vertices have no extent, so a point cloud's measures are all zero.

        Returns
        -------
        measures : array-like
            A length-``M`` vector of measures.
        '''
        return simplex_measures(coords, topo.indices)

    @calc('_auto_simplex_properties')
    def proc_auto_simplex_properties(measures, order):
        '''Properties that the geometry computes about its own simplices.

        This is the hook through which derived per-simplex quantities --- a
        mesh's surface areas, for example --- reach ``simplex_properties``.
        The base geometry computes none.

        Returns
        -------
        _auto_simplex_properties : pcollections.llist
            One lazy dictionary of computed properties per simplex order.
        '''
        return llist(ldict() for _ in range(order + 1))

    @calc('simplex_properties', lazy=False)
    def proc_simplex_properties(simplex_properties, order, topo,
                                _auto_simplex_properties):
        '''Normalizes the properties of each simplex order.

        Computed properties are merged in first, so that a property the user
        supplied under the same name takes precedence.

        Returns
        -------
        simplex_properties : pcollections.llist
            One lazy dictionary of properties per simplex order.
        '''
        n = order + 1
        seq = [None] * n if simplex_properties is None else list(
            simplex_properties)
        if len(seq) != n:
            raise ValueError(
                f"simplex_properties must have {n} entries (one per simplex"
                f" order, 0 through {order}); found {len(seq)}")
        res = []
        for k in range(n):
            merged = dict(_auto_simplex_properties[k])
            merged.update(normalize_properties(seq[k], (topo.simplex_count[k],)))
            for prop in merged.values():
                check_property_interp(prop, topo)
            res.append(ldict(merged))
        return llist(res)

    def _prop_for(self, name, order, /):
        if order is None:
            return super()._prop_for(name, None)
        if not (0 <= order <= self.order):
            raise IndexError(
                f"simplex order {order} is out of range; this geometry has"
                f" orders 0 through {self.order}")
        props = self.simplex_properties[order]
        if name in props:
            return props[name]
        # A vertex (order 0) property may be asked for when only a coordinate
        # property exists; in that case the coordinate property restricted to
        # the coordinates the topology actually uses is the answer.
        if order == 0 and name in self.properties:
            return _restrict_property(
                self.properties[name], self.vertex_mask, self.vertex_count)
        raise KeyError(f"no such simplex property: ({order}, {name!r})")

    def _prop_container(self, order, /):
        if order is None:
            return self.properties
        return self.simplex_properties[order]

    def _install_props(self, order, props, /):
        # simplex_properties is a sequence with one entry per simplex order, so
        # replacing the properties of one order means rebuilding the sequence;
        # installing the entry itself in place of the sequence is an error.
        if order is None:
            return super()._install_props(None, props)
        seq = [dict(d) for d in self.simplex_properties]
        seq[order] = props
        return {'simplex_properties': llist(seq)}

    def _prop_spatial_shape(self, order, /):
        if order is None:
            return self.property_shape
        return (self.simplex_count[order],)

    def _eq_data(self, /):
        # Only the coordinates the topology uses identify the geometry; extra
        # coordinates are ignored, as the README requires.
        return (self.topo, self.coords[(Ellipsis, self.vertex_mask)]
                if self.vertex_mask is not None else self.coords)

    def __getitem__(self, index):
        ordered = index if isinstance(index, tuple) else (index,)
        # `geom[prop]` and `geom[0, prop]` differ for simplex geometries: the
        # former is the coordinate property for every coordinate, while the
        # latter is the vertex property, which falls back to the coordinate
        # property restricted to the coordinates the topology uses.
        if len(ordered) == 1 and not isinstance(
                ordered[0], (list, tuple)):
            return self._prop_value(ordered[0], None, ())
        return super().__getitem__(index)


# Utilities ##################################################################

def _restrict_property(prop, mask, count, /):
    '''Returns a property restricted to a mask of its spatial positions.'''
    sel = (Ellipsis, mask)
    pmask = prop.mask
    if pmask is not None and getattr(pmask, 'ndim', 0) > 0:
        pmask = pmask[sel]
    return Property(
        prop.value[sel], (count,), backend=prop.backend,
        vartype=prop.vartype, interp=prop.interp, extrap=prop.extrap,
        dtype=prop.dtype, mask=pmask,
        null=prop.null, detach=prop.detach)


def _is_boolean_mask(x, /):
    '''Determines whether ``x`` is an array-like boolean mask.'''
    if not hasattr(x, 'dtype'):
        return False
    return getattr(x.dtype, 'kind', None) == 'b'


def is_geometry(x, /):
    '''Determines whether ``x`` is a ``Geometry``.

    Parameters
    ----------
    x : object
        The object to test.

    Returns
    -------
    bool
        ``True`` if ``x`` is a ``Geometry``.
    '''
    return isinstance(x, Geometry)


def is_simplex_geometry(x, /):
    '''Determines whether ``x`` is a ``SimplexGeometry``.

    Parameters
    ----------
    x : object
        The object to test.

    Returns
    -------
    bool
        ``True`` if ``x`` is a ``SimplexGeometry``.
    '''
    return isinstance(x, SimplexGeometry)
