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
# Triangle Meshes: `TriMesh` and `TriTopology`

:::{admonition} Warning: This page was written with AI assistance.
:class: warning

This page was written using AI assistance and has not yet been carefully
reviewed by a human. Its code runs and its claims are checked against the test
suite, but a person has not read it end to end. Treat it as an unreviewed draft:
verify the behaviour you depend on against the API reference and the tests, and
report anything that looks wrong.
:::

A `TriMesh` is a surface made of triangles. Its topology, `TriTopology`, stores a
`(3, M)` corner matrix; each column names the three positions of one triangle,
in the order that gives its winding. The winding says which side of the
triangle is outside, which matters when the mesh is used as the boundary of a
solid.

:::{admonition} What this demonstrates
:class: tip
- `euclib.trimesh(coords, corners)`, with coordinates as `(D, N)` and corners as
  `(3, M)`.
- That the area is per triangle in `measures`, and the total is their sum.
- Reading a position on the surface as a `TriLoc` and converting it back.
- A vertex property and a per-triangle property.
:::

## A square

Four positions and two triangles make a unit square. The two triangles share
the diagonal from the first position to the third.

```{code-cell}
import numpy as np
import euclib as el

coords = np.array([[0.0, 1.0, 1.0, 0.0],
                   [0.0, 0.0, 1.0, 1.0],
                   [0.0, 0.0, 0.0, 0.0]])
corners = np.array([[0, 0],
                    [1, 2],
                    [2, 3]])
mesh = el.trimesh(coords, corners)

print('geometry :', type(mesh).__name__)
print('topology :', type(mesh.topo).__name__)
print('positions:', mesh.coord_count)
print('triangles:', mesh.topo.simplex_count[2])
print('areas    :', np.asarray(mesh.measures))
print('area     :', float(np.sum(mesh.measures)))
print('centroid :', np.asarray(mesh.centroid).round(3))
```

The same two triangles with one position lifted out of the plane are a folded
surface. The topology is unchanged; only the coordinates are new.

```{code-cell}
lift = np.array([[0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0]])
folded = el.TriMesh(coords + lift, mesh.topo)
print('shared topology:', folded.topo is mesh.topo)
print('areas          :', np.asarray(folded.measures))
```

## Positions on the surface

A `TriLoc` names a triangle and two barycentric weights; the third weight is
whatever makes the three sum to one. `to_local` answers a position on the
surface, and `to_global` puts it back.

```{code-cell}
point = np.array([[0.25], [0.25], [0.0]])
loc = mesh.to_local(point)
print('triangle index:', np.asarray(loc.index))
print('weights       :', np.asarray(loc.weight).ravel())
print('back to space :', np.asarray(mesh.to_global(loc)).ravel())
```

## Properties

A property at the positions is one value per coordinate; a property of the
triangles is one value per triangle and is read with `mesh[2, name]`. The
built-in `surface_area` property is an example of the per-triangle kind.

```{code-cell}
mesh = mesh.withprop('height', coords[0])
print('height at the corners :', np.asarray(mesh['height']))
print('height at a point     :', float(mesh.prop(
    'height', at=np.array([[0.25], [0.25], [0.0]]))[0]))
print('per-triangle area     :', np.asarray(mesh[2, 'surface_area']))
```

The one-line constructor infers the topology, but an explicit `TriTopology` is
what a caller uses when several geometries should share one surface.

```{code-cell}
topology = el.TriTopology(corners)
same = el.TriMesh(coords, topology)
print('same triangle count:', same.topo.simplex_count[2])
```

:::{seealso}
- [A cube as a triangle mesh](../examples/primitives/cube.md) and
  [spheres and tessellation](../examples/primitives/spheres.md) for closed
  surfaces.
- [Convex hulls](../examples/queries/convex-hull.md) for building a surface
  from points.
- [Clipping and sectioning](../examples/queries/clipping-and-sectioning.md) and
  [boolean operations](../examples/queries/boolean-operations.md) for
  operations that cut a closed mesh.
- The API reference for [`TriMesh`](../api/euclib-types.md#trimesh),
  [`TriTopology`](../api/euclib-types.md#tritopology), and
  [`TriLoc`](../api/euclib-types.md#triloc).
:::
