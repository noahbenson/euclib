---
jupytext:
  cell_metadata_filter: -all
  formats: md:myst
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.11.5
kernelspec:
  display_name: Python (euclib)
  language: python
  name: euclib
---
# Data Types: Geometries and Topologies

:::{admonition} Warning: This page was written with AI assistance.
:class: warning

This page was written using AI assistance and has not yet been carefully
reviewed by a human. Its code runs and its claims are checked against the test
suite, but a person has not read it end to end. Treat it as an unreviewed draft:
verify the behaviour you depend on against the API reference and the tests, and
report anything that looks wrong.
:::

Every object in `euclib` is made of two parts that are deliberately kept apart:
a **geometry**, which places something in space, and a **topology**, which says
which positions are connected to which. A geometry owns a topology and a matrix
of coordinates; the topology owns the connectivity alone. Changing the
coordinates changes where the object is, and changing the topology changes what
it is made of.

This section introduces each of the six main geometry types and the topology
that goes with it. The pages below use the same two or three ideas throughout:
coordinates are stored as a `(D, N)` matrix with one column per position,
properties are arrays whose last dimensions match the positions they belong to,
and local coordinates name a position inside an element.

:::{admonition} What this demonstrates
:class: tip
- The split between a geometry and its topology, and why it is useful.
- The six geometry types, their topologies, and the local coordinate type each
  uses.
- The shape of a coordinate matrix and of a property array.
- How to read a position's local coordinate and turn it back into a global one.
:::

## The six types

| Geometry | Topology | Local coordinate | One position per | Primary simplex |
|---|---|---|---|---|
| [`VertexSet`](points.md) | `VertexTopology` | `VertexLoc` | point | point |
| [`SegPath`](segments.md) | `SegTopology` | `SegLoc` | segment corner | segment |
| [`TriMesh`](triangles.md) | `TriTopology` | `TriLoc` | triangle corner | triangle |
| [`TetMesh`](tetrahedra.md) | `TetTopology` | `TetLoc` | tetrahedron corner | tetrahedron |
| [`PrismMesh`](prisms.md) | `PrismTopology` | `PrismLoc` | prism corner, on each face | prism |
| [`Grid`](grids.md) | `GridTopology` | `GridLoc1/2/3` | cell | cell (a box) |

The first five are *simplex* geometries: their elements are points, segments,
triangles, or tetrahedra, and their topology stores a corner matrix with one row
per corner. A grid is not a simplex geometry: its cells are boxes, its
coordinates are an affine matrix rather than a matrix of positions, and its
local coordinate names a cell and a fractional position within it.

## A geometry and its topology

The explicit route builds the topology first and then hands it to the geometry.
The one-line constructors do the same thing for the common cases; this page uses
the explicit route because it shows the two parts.

```{code-cell}
import numpy as np
import euclib as el

# Three positions: the columns are (0, 0, 0), (1, 0, 0), and (0, 1, 0).
coords = np.array([[0.0, 1.0, 0.0],
                   [0.0, 0.0, 1.0],
                   [0.0, 0.0, 0.0]])

# One triangle, whose corners are positions 0, 1, and 2.
corners = np.array([[0], [1], [2]])
topology = el.TriTopology(corners)
mesh = el.TriMesh(coords, topology)

print('geometry :', type(mesh).__name__)
print('topology :', type(mesh.topo).__name__)
print('dimension:', mesh.dim)
print('positions:', mesh.coord_count)
print('triangles:', mesh.topo.simplex_count[2])
print('area     :', round(float(np.sum(mesh.measures)), 6))
```

`mesh.topo is topology` is `True`: a geometry does not copy the topology it is
given. Two geometries can share one topology, which is how a sheet can have two
different surfaces while keeping one set of triangles.

```{code-cell}
raised = el.TriMesh(coords + np.array([[0.0], [0.0], [0.5]]), topology)
print('same topology:', raised.topo is topology)
print('original z   :', np.asarray(mesh.coords)[2])
print('raised z     :', np.asarray(raised.coords)[2])
print('both areas   :', round(float(np.sum(mesh.measures)), 6),
      round(float(np.sum(raised.measures)), 6))
```

The triangle was moved without being re-triangulated, and its area did not
change.

## Coordinates and properties

A geometry's `coords` matrix has one column per position. A property is an array
whose trailing dimensions are those positions, so a scalar property has shape
`(N,)` and a vector property has shape `(C, N)`. The leading dimensions are
channels, which is the `(C..., X...)` convention described in the
[design page](../intro/design.md).

```{code-cell}
height = np.array([0.0, 1.0, 0.0])
mesh = mesh.withprop('height', height)
print('height at the corners:', np.asarray(mesh['height']))
print('height at a point    :',
      np.asarray(mesh.prop('height', at=np.array([[0.25], [0.25], [0.0]]))))
```

A property may be read at a position inside an element, not only at its
corners. The interpolation method and its order are metadata on the property;
the [interpolation pages](../examples/properties/interpolation.md) cover them.

## Local coordinates

A local coordinate names an element and a position within it. A triangle's
local coordinate, for example, holds a triangle index and two barycentric
weights; the third weight is whatever makes the three sum to one. The geometry
turns a global position into a local one and back:

```{code-cell}
point = np.array([[0.25], [0.25], [0.0]])
loc = mesh.to_local(point)
print('triangle index:', np.asarray(loc.index))
print('two weights   :', np.asarray(loc.weight).ravel())
print('back to space :', np.asarray(mesh.to_global(loc)).ravel())
```

Every geometry offers `dim`, `coord_count`, `topo`, `coords`, `measures`,
`withprop`, `prop`, `to_local`, and `to_global`. The pages for each type say
what the elements are and give the shortest useful example of each.

## The type pages

- [Points: `VertexSet` and `VertexTopology`](points.md)
- [Paths: `SegPath` and `SegTopology`](segments.md)
- [Triangle meshes: `TriMesh` and `TriTopology`](triangles.md)
- [Tetrahedral meshes: `TetMesh` and `TetTopology`](tetrahedra.md)
- [Prism meshes: `PrismMesh` and `PrismTopology`](prisms.md)
- [Grids: `Grid` and `GridTopology`](grids.md)

:::{seealso}
- [One-line constructors](../examples/construction/constructors.md) for the
  short way to build each type.
- [Design principles](../intro/design.md) for immutability, laziness, and the
  `(C..., X...)` shape convention.
- The API reference for [`euclib.types`](../api/euclib-types.md) and
  [`euclib.abc`](../api/euclib-abc.md).
:::
