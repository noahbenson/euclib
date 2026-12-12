---
name: euclib
description: >
  Use when writing Python that represents, transforms, interpolates, or
  queries 2D/3D Euclidean geometry with euclib: point clouds, paths,
  triangle and tetrahedral meshes, prism sheets, image grids, attached
  properties, distances, intersections, and resampling. Covers the
  immutable lazy data model, array shapes, constructors, property API,
  and operations.
---
# euclib

`euclib` is a Python library for tracking data associated with 2D and 3D
Euclidean space. It represents points, paths, triangle and tetrahedral
meshes, prism sheets, and image grids; carries named *properties* on them;
and measures, interpolates, intersects, and resamples them.

Its defining rules are that geometry is **immutable**, computation is
**lazy** and cached, and **properties travel with the geometry**. This
skill targets euclib 0.1.x.

## Install and first example

```sh
pip install euclib
# From a pre-release checkout:
pip install "euclib @ git+https://github.com/noahbenson/euclib"
# Optional numeric backends:
pip install "euclib[torch]" "euclib[quant]"
```

```python
import numpy as np
import euclib as el

# Coordinates are (D, N): one COLUMN per position.
coords = np.array([[0., 1., 0.],
                   [0., 0., 1.],
                   [0., 0., 0.]])
# Triangle corners are (3, M): one COLUMN per triangle.
corners = np.array([[0], [1], [2]], dtype=np.int64)

mesh = el.trimesh(coords, corners)
mesh = mesh.withprop('height', coords[2])

print(mesh['height'])                 # values stored at the corners
print(mesh.prop('height', at=np.array([[0.25], [0.25], [0.0]])))
print(float(np.sum(mesh.measures)))   # a triangle's area
print(mesh[2, 'surface_area'])        # per-triangle property
```

## Core model

A geometry has three parts:

- `coords`: where the object is in space.
- `topo`: what is connected to what, independent of where it lies.
- `properties`: named values attached to coordinates or to simplices.

| Geometry | Topology | Local coordinate | Coordinate payload |
|---|---|---|---|
| `VertexSet` | `VertexTopology` | `VertexLoc` | `(D, N)` points |
| `SegPath` | `SegTopology` | `SegLoc` | `(D, N)` points |
| `TriMesh` | `TriTopology` | `TriLoc` | `(D, N)` points |
| `TetMesh` | `TetTopology` | `TetLoc` | `(D, N)` points |
| `PrismMesh` | `PrismTopology` | `PrismLoc` | `(2, D, N)` |
| `Grid` | `GridTopology` | `GridLoc1/2/3` | affine `(D+1, D+1)` |

`VertexSet`, `SegPath`, `TriMesh`, and `Grid` work in 2D and 3D;
`TetMesh` and `PrismMesh` are 3D only. `TriMesh` is a surface; `TetMesh`
and `PrismMesh` enclose volume.

### Topology

For a simplex topology, `geom.topo.indices` is an integer corner matrix with
one column per primary simplex. `geom.topo.simplex_count[k]` counts simplices
of order `k` up to the primary order: 0 points, 1 segments, 2 triangles, 3
tetrahedra. `geom.topo.simplices[k]` gives their corner matrices, and
`geom.topo.vertex_count` counts referenced coordinates. `geom.coord_count`
counts the coordinates a geometry is built for (for a prism, positions per
face; for a grid, cells).

Coordinates and topology are separate objects. Several geometries can share
one topology while placing it differently:

```python
topo = el.TriTopology(corners)
a = el.TriMesh(coords_a, topo)
b = el.TriMesh(coords_b, topo)
assert a.topo is b.topo
```

### Shapes

A coordinate matrix is `(D, N)`, where `D` is 2 or 3 and `N` is the number
of coordinates. Columns are positions; rows are axes.

A coordinate property ends in the spatial dimension `N`. A scalar property
has shape `(N,)`; a channel-valued property has `(C..., N)`, so a 3-vector
per point has shape `(3, N)`. A simplex property ends in `M_k`, the number
of order-`k` simplices. A grid property is image-shaped:
`(C..., *grid.shape)`. For a voxel image `(R, C, S)`, a 2x3 Jacobian per
voxel has shape `(2, 3, R, C, S)`.

This is the `(C..., X...)` convention: channel dimensions first, spatial
dimensions last. For PyTorch model code, add the batch dimension outside.

### Global and local coordinates

Functions taking global positions use a `(D, Q)` matrix and the parameter
name `coords`; functions taking local coordinates use `locs`. Convert with
`geom.to_local(coords)` and `geom.to_global(locs)`.

- `VertexLoc(index)`
- `SegLoc(index, weight)`: weight is 1 at the first corner, 0 at the second.
- `TriLoc(index, weight)`: two barycentric weights; the third is implied.
- `TetLoc(index, weight)`: three weights; the fourth is implied.
- `PrismLoc(index, weight, height)`: `height` runs from 0 to 1 between faces.
- `GridLoc1(sx)`, `GridLoc2(sx, sy)`, `GridLoc3(sx, sy, sz)`: fractional
  indices.

Use `el.GridLoc2(sx=..., sy=...)` or `grid.topo.Loc(...)`; the accessed name
is available on the topology too.

## Constructors

The one-line constructors build a topology for you:

```python
el.points(coords, vertices=None, properties=None, metadata=None)
el.segpath(coords, vertices=None, properties=None, metadata=None)
el.trimesh(coords, corners, properties=None, metadata=None)
el.tetmesh(coords, corners, properties=None, metadata=None)
el.prismmesh(coords, corners, properties=None, metadata=None)
el.grid(shape, affine=None, dtype=None, properties=None, metadata=None)
```

- `points` treats every coordinate as a point, or the indices in `vertices`.
- `segpath` joins consecutive coordinates; repeat the first point to close a
  loop. Pass `vertices` to choose a subset and an order.
- `trimesh` and `tetmesh` take corners as `(3, M)` or `(4, M)` integer
  matrices, one column per simplex. They take connectivity; they do not
  infer it from coordinates alone.
- `prismmesh` takes `(2, D, N)` coordinates, one plane per face, and one
  shared `(3, M)` triangle matrix.
- `grid` takes a shape of one to three axes and an optional affine; the
  default affine is the identity.

For explicit construction, build the topology first:

```python
topo = el.TriTopology(corners)
mesh = el.TriMesh(coords, topo)
```

### Grids

A grid stores an affine that maps integer cell indices to the global
coordinates of cell **centers**. The affine is `(D+1, D+1)`; its last row
is `[0, ..., 0, 1]`. `grid.shape` is the cell count per axis,
`grid.spacing` is one index step, `grid.origin` is the corner half a step
before the first center, and `grid.bbox` is the covered region.

```python
grid = el.grid((4, 5))                    # identity affine
grid = el.grid((4, 5), affine=matrix)     # matrix maps index -> center
image = np.zeros((4, 5))
grid = grid.withprop('value', image)
```

Grids convert to meshes with `grid.to_trimesh()` (2D) or
`grid.to_tetmesh()` (3D). `rasterize` returns a grid; `streamlines` returns
a path on a grid.

### Prisms

A prism mesh is two triangle sheets with one shared topology and two
coordinate planes. `prism.elevation(h)` returns a `TriMesh` at fraction `h`
between the faces; `prism.to_tetmesh()` decomposes each prism into
tetrahedra. A prism property may carry an elevation axis: pass
`(elevations, values)` where values are `(E, N)`.

## Properties

Attach a property with `withprop`, which returns a **new** geometry:

```python
mesh = mesh.withprop('height', values)             # coordinate property
mesh = mesh.withprop((2, 'flux'), per_triangle)    # simplex property
mesh = mesh.withprop('height', interp=0)           # metadata only
mesh = mesh.dropprop('height')
```

`properties` is a lazy mapping from name to `Property`. A property carries
its value plus these fields:

- `interp`: interpolation. `0` is nearest; `1` is linear; higher orders use
  `('polynomial', 2)` or `('polynomial', 3)`. The default is linear for
  quantitative (floating/complex) data and nearest for qualitative data.
- `extrap`: `None` (the default) returns the null value outside the object;
  `0` returns the value at the nearest point on it.
- `mask`: boolean mask in the spatial shape. `True` means the value is
  valid; `False` marks it missing.
- `null`: value used for missing or unavailable results. The default is
  `NaN` for floating data and a zero-like value otherwise.
- `border`: grid-only edge continuation: `'constant'`,
  `'half-symmetric'` (default), or `'whole-symmetric'`.
- `gradient`: optional derivative data shaped `(C..., D, N)`.
- `vartype`: `'quantitative'` or `'qualitative'`; inferred by default.

Read stored values and interpolate:

```python
values = mesh['height']                    # all stored values
values = mesh['height', mask]              # select spatial positions
flux = mesh[2, 'flux']                     # order-2 (triangle) property
at_points = mesh.prop('height', at=points) # global positions
at_local = mesh.prop('height', at=loc)     # local coordinates
outside = mesh.prop('height', at=points, extrap=0)
meta = mesh.propinfo('height')             # the Property object
```

`prop` reads only coordinate properties. Use `mesh[k, name]` for a simplex
property; `mesh['name']` and `mesh[0, 'name']` differ when the topology
references only some of the coordinates. `mesh[['a', 'b']]` returns both.

Derivatives of the interpolated field:

```python
mesh.propgrad('height', at=points)   # (C..., D, Q)
mesh.prophess('height', at=points)   # (C..., D, D, Q)
```

These are defined on simplex geometries; grids and prisms do not expose
them. A nearest-neighbour field has zero gradient between its regions; a
linear field has zero hessian. Above linear order, supply `gradient=` for
an exact fit when the data has one.

## Operations

Most operations are exported as `el.<name>`. `sample`, `transfer`,
`positions_of`, `ray_crossings`, and `voxel_segment_intersections` live in
`el.ops`. They return new objects or arrays and never mutate their inputs.

Measures and basic queries:

- `geom.measures`: one measure per simplex. Sum for a total. `.length`,
  `.area`, and `.volume` are the per-simplex aliases; `.centroid`,
  `.inertia`, and `.bbox` are also available on simplex geometries.
- `el.distance(a, b)`: distance from each position of `b` to `a`; a point
  inside `a` has distance zero. The result is non-negative.
- `el.nearest(a, b)`: the nearest position on `a` for each position of `b`.
- `el.separation(a, b)`: the smallest distance between the two geometries.
- `el.contains(geom, points)`: boolean membership. For a `TriMesh` this
  means lying *on* the surface; a `TetMesh` also contains its interior.
- `el.geodesic(geom, sources)`: distance along simplex edges from the
  nearest source; unreachable coordinates are infinite.

Fitting and frames:

- `el.fit_line(points)` returns `(origin, direction)`.
- `el.fit_plane(points)` returns `(origin, normal)`.
- `el.principal_axes(points)` returns `(origin, axes)`, axes ordered by
  descending spread.
- `el.oriented_bounding_box(points)` and
  `el.minimum_volume_bounding_box(points)` return `(center, axes,
  extents)`.
- `el.convex_hull(points)` returns a `SegPath` in 2D or a `TriMesh` in 3D.

Mesh and path processing:

- `el.subdivide(mesh, iterations=1, max_edge=None)` splits triangles into
  four while preserving area and volume.
- `el.merge_colinear(path)` removes redundant collinear corners.
- `el.smooth(geom, values)` returns a `Property`, not a geometry; attach it
  with `withprop`.
- `el.clip(mesh, origin, normal)` keeps one side of a plane and caps the
  cut; `el.section(mesh, origin, normal)` returns the cut outline.
- `el.boolean_union`, `el.boolean_intersection`, and
  `el.boolean_difference` operate on closed 3D `TriMesh` solids.

Intersections and resampling:

- `el.path_crossings(path, mesh)` returns `(points, segments, triangles)`.
- `el.path_intersections(first, second)` returns crossing points and both
  segment indices.
- `el.mesh_intersections(first, second)` returns the crossing segments as a
  `SegPath`.
- `el.ops.ray_crossings(origins, directions, mesh)` returns crossing
  points, ray indices, triangle indices, and distances.
- `el.voxel_intersections(mesh, grid)` and
  `el.voxel_surface_intersections(mesh, grid)` return `(pieces, voxels)`.
- `el.integrate(mesh, grid, values)` integrates a tetrahedral field over
  each voxel.
- `el.rasterize(path, pitch=..., origin=..., fill=True)` returns a boolean
  grid image.
- `el.streamlines(grid, vector, start=..., step=...)` traces a grid vector
  field and returns a `SegPath`.
- `el.ops.sample(source, target, property)` reads the source at the target's
  positions; `el.ops.transfer(source, target, property)` returns a copy of
  the target carrying the sampled property.

`positions_of(geom)` tells you where a geometry's data lives: simplex
coordinates, grid cell centers, or a prism's two surfaces. Sampling happens
at those positions when a property is transferred.

## Transforms, metadata, and backends

```python
T = el.types.affine_translation([1., 2., 3.])
S = el.types.affine_scaling([2., 2., 2.])
moved = mesh.transformed(T @ S)       # new geometry, same topology
back = moved.transformed((T @ S).inverse)
points = (T @ S).apply(coords)
```

`el.types.Affine(matrix)` wraps any `(D+1, D+1)` affine matrix. Transforms
compose with `@`, invert with `.inverse`, and decompose with `.decompose()`.
`geom.transformed` carries properties over unchanged.

Metadata is separate from properties: `geom.withmeta(unit='mm')`,
`geom.dropmeta('unit')`, and `dict(geom.metadata)`. For many small edits,
`t = geom.transient()` gives a mutable scratch copy; assign fields, then
freeze it with `t.persistent()`.

`euclib` works with NumPy arrays, PyTorch tensors, and Pint quantities. The
backend is normally inferred from the data; class constructors also accept
`backend='numpy'` or `'torch'`. Keep tensors as tensors until the final
conversion, and avoid `np.asarray` on a tensor that requires a gradient.
Pint quantities carry their units through coordinates, properties, and
measures; directions and axes are unitless.

The optional C extension is a speedup, not a correctness requirement.
`el.using_c_extension` reports whether it is active; a pure-Python fallback
runs otherwise.

## Common pitfalls

- Do not build coordinates as `(N, D)`. `euclib` uses `(D, N)`.
- Do not pass one row per triangle. `corners` has one column per simplex,
  so it is `(3, M)` or `(4, M)`.
- Do not expect `withprop` to mutate. Reassign the result:
  `mesh = mesh.withprop(...)`. Item assignment raises.
- Do not read a simplex property with `prop` or a bare name. Use
  `mesh[k, name]`, and attach it with `withprop((k, name), values)`.
- Do not expect extrapolation by default. Pass `extrap=0`, or expect the
  null value outside the geometry.
- Remember that a mask's `True` means valid. `False` marks missing data.
- Remember that a grid index names a cell *center*, not a corner; the origin
  is half a step before the first center.
- Do not treat a `TriMesh` as a volume. Use a `TetMesh`, a `PrismMesh`, or a
  grid when containment means the interior.
- Do not expect a signed distance. `distance` is non-negative; `contains`
  answers the inside/outside question.
- Boolean operations and clipping need closed triangle meshes in 3D.
- Treat input arrays as borrowed: constructing a geometry does not copy
  them, so do not mutate one afterward.
- `measures` is per simplex. Use `float(np.sum(geom.measures))` for a total.

## Where to look

- Getting started: `docs/euclib/intro/getting-started.md`
- Data types: `docs/euclib/types/overview.md`
- Examples: `docs/euclib/examples/index.md`
- API reference: `docs/euclib/api/euclib.md`
- Published documentation: https://noahbenson.github.io/euclib/
