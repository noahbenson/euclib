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
# Tetrahedral Meshes: `TetMesh` and `TetTopology`

:::{admonition} Warning: This page was written with AI assistance.
:class: warning

This page was written using AI assistance and has not yet been carefully
reviewed by a human. Its code runs and its claims are checked against the test
suite, but a person has not read it end to end. Treat it as an unreviewed draft:
verify the behaviour you depend on against the API reference and the tests, and
report anything that looks wrong.
:::

A `TetMesh` is a volume filled with tetrahedra. Its topology, `TetTopology`,
stores a `(4, M)` corner matrix, one column per tetrahedron. Unlike a triangle
mesh, which is a surface, a tetrahedral mesh has an interior: a position can be
inside one of its elements, and properties can be read throughout the volume.

:::{admonition} What this demonstrates
:class: tip
- `euclib.tetmesh(coords, corners)`, with four corners per tetrahedron.
- That `measures` holds each tetrahedron's volume, and their sum is the mesh's.
- Reading an interior position as a `TetLoc` and converting it back.
- The centroid and inertia tensor that every simplex geometry provides.
:::

## One tetrahedron

The unit tetrahedron has one corner at the origin and one on each positive
coordinate axis. Its volume is one sixth.

```{code-cell}
import numpy as np
import euclib as el

coords = np.array([[0.0, 1.0, 0.0, 0.0],
                   [0.0, 0.0, 1.0, 0.0],
                   [0.0, 0.0, 0.0, 1.0]])
corners = np.array([[0], [1], [2], [3]])
tet = el.tetmesh(coords, corners)

print('geometry :', type(tet).__name__)
print('topology :', type(tet.topo).__name__)
print('positions:', tet.coord_count)
print('elements :', tet.topo.simplex_count[3])
print('volume   :', round(float(np.sum(tet.measures)), 6))
print('centroid :', np.asarray(tet.centroid).round(3))
```

`TetTopology` is the explicit form of the same topology. The four rows are the
four corners, and the column order is the tetrahedron's orientation.

```{code-cell}
topology = el.TetTopology(corners)
explicit = el.TetMesh(coords, topology)
print('same elements:', explicit.topo.simplex_count[3])
print('same volume  :', round(float(np.sum(explicit.measures)), 6))
```

## Positions in the volume

A `TetLoc` names a tetrahedron and three barycentric weights. A position inside
the unit tetrahedron, such as `(0.2, 0.2, 0.2)`, has a local coordinate whose
weights sum to less than one; the fourth weight is the remainder.

```{code-cell}
point = np.array([[0.2], [0.2], [0.2]])
loc = tet.to_local(point)
print('element index:', np.asarray(loc.index))
print('weights      :', np.asarray(loc.weight).ravel())
print('back to space:', np.asarray(tet.to_global(loc)).ravel())
```

## Properties and measures

A scalar property has one value per corner and is interpolated through the
volume. The `measures` field is the per-element volume, and `volume` is the
corresponding convenience field.

```{code-cell}
values = coords[0] + 2.0 * coords[1]
tet = tet.withprop('f', values)
print('values at the corners:', np.asarray(tet['f']))
print('at the interior point:', float(tet.prop(
    'f', at=np.array([[0.2], [0.2], [0.2]]))[0]))
print('volumes              :', np.asarray(tet.measures))
print('volume field         :', np.asarray(tet.volume))
```

The centroid and inertia tensor are computed from the elements and their
measures. The inertia is about the centroid.

```{code-cell}
print('centroid:', np.asarray(tet.centroid).round(3))
print('inertia :', np.asarray(tet.inertia).round(6))
```

:::{seealso}
- [Tetrahedral meshes and volumes](../examples/primitives/tetrahedral-meshes.md)
  for building a volume.
- [Integrating a volume's field over a grid](../examples/intersections/mesh-grid-integration.md)
  for using a tetrahedral mesh with a grid.
- [Boolean operations](../examples/queries/boolean-operations.md) and
  [clipping](../examples/queries/clipping-and-sectioning.md) for operations
  that use the volume.
- The API reference for [`TetMesh`](../api/euclib-types.md#tetmesh),
  [`TetTopology`](../api/euclib-types.md#tettopology), and
  [`TetLoc`](../api/euclib-types.md#tetloc).
:::
