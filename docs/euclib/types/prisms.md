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
# Prism Meshes: `PrismMesh` and `PrismTopology`

:::{admonition} Warning: This page was written with AI assistance.
:class: warning

This page was written using AI assistance and has not yet been carefully
reviewed by a human. Its code runs and its claims are checked against the test
suite, but a person has not read it end to end. Treat it as an unreviewed draft:
verify the behaviour you depend on against the API reference and the tests, and
report anything that looks wrong.
:::

A `PrismMesh` is a sheet with two faces: two triangle surfaces that share one
set of triangles but have different coordinates. It is the natural type for a
layered object where the two sides are the same tessellation seen at different
heights, such as a sheet of metal or a cortical surface. Its topology,
`PrismTopology`, is a triangle topology with one extra local dimension: a
position names a triangle, a point within its triangle, and an elevation between
the two faces.

:::{admonition} What this demonstrates
:class: tip
- The `(2, D, N)` coordinate matrix of a prism mesh: two faces, each with the
  same `N` positions.
- Building a prism mesh from two surfaces and one triangle topology.
- `measures`, which holds each prism's volume.
- `elevation(h)`, which returns the triangle surface at a height between the
  faces.
- `to_tetmesh()`, which turns each prism into three tetrahedra.
:::

## A single prism

The two faces are two copies of one triangle, with the top copy raised. Their
coordinates are stacked along a leading axis, and the topology names the three
triangle corners once.

```{code-cell}
import numpy as np
import euclib as el

bottom = np.array([[0.0, 1.0, 0.0],
                   [0.0, 0.0, 1.0],
                   [0.0, 0.0, 0.0]])
top = bottom + np.array([[0.0], [0.0], [1.0]])
corners = np.array([[0], [1], [2]])

prism = el.prismmesh(np.array([bottom, top]), corners)
print('geometry  :', type(prism).__name__)
print('topology  :', type(prism.topo).__name__)
print('positions :', prism.coord_count)
print('triangles :', prism.topo.simplex_count[2])
print('coords    :', np.shape(prism.coords))
print('volume    :', round(float(np.sum(prism.measures)), 6))
```

The triangle has area 0.5 and the prism is one unit tall, so its volume is 0.5.
`prism.measures` has one entry per prism, not per face.

## Intermediate surfaces

An elevation is a fraction between the two faces: 0 gives the bottom face, 1
the top, and 0.5 the average. Because the faces share their triangles, an
elevation only needs a new coordinate matrix, and `elevation` returns a
`TriMesh`.

```{code-cell}
for height in (0.0, 0.5, 1.0):
    surface = prism.elevation(height)
    print(f'{height:.1f}: {type(surface).__name__}, '
          f'{surface.topo.simplex_count[2]} triangle(s)')
print('halfway z:', np.asarray(prism.elevation(0.5).coords)[2])
```

## From prisms to tetrahedra

Each prism is split into three tetrahedra, which gives a `TetMesh` with the same
volume. That is how a layered sheet becomes usable by volume algorithms.

```{code-cell}
solid = prism.to_tetmesh()
print('tetrahedra:', solid.topo.simplex_count[3])
print('volume    :', round(float(np.sum(solid.measures)), 6))
```

:::{admonition} Prism properties
:class: note
A prism property may carry an elevation axis, so it can vary through the
thickness of the sheet as well as across it. The
[prism sweeps page](../examples/primitives/prism-sweeps.md) shows that form;
this page stays with the geometry so the two-face structure is clear.
:::

:::{seealso}
- [Prism sweeps](../examples/primitives/prism-sweeps.md) for a curved sheet and
  elevation-valued properties.
- [Tetrahedral meshes](tetrahedra.md) for the volume type a prism converts to.
- The API reference for [`PrismMesh`](../api/euclib-types.md#prismmesh),
  [`PrismTopology`](../api/euclib-types.md#prismtopology), and
  [`PrismLoc`](../api/euclib-types.md#prismloc).
:::
