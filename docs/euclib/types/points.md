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
# Points: `VertexSet` and `VertexTopology`

:::{admonition} Warning: This page was written with AI assistance.
:class: warning

This page was written using AI assistance and has not yet been carefully
reviewed by a human. Its code runs and its claims are checked against the test
suite, but a person has not read it end to end. Treat it as an unreviewed draft:
verify the behaviour you depend on against the API reference and the tests, and
report anything that looks wrong.
:::

A `VertexSet` is a cloud of positions. It is the simplest geometry in the
library: every position is an element of its own, with no interior and no edges
between positions. Its topology, `VertexTopology`, is a `(1, N)` matrix naming
the positions that take part; usually every coordinate takes part, but a
topology can also name a subset.

:::{admonition} What this demonstrates
:class: tip
- `euclib.points(coords)`, and building a `VertexSet` explicitly from a
  `VertexTopology`.
- That a point cloud's positions are its elements, so its simplex count is the
  number of positions.
- A property attached to the positions, read back at those positions.
- A local coordinate: for a point cloud, it is just the index of a point.
:::

## A cloud

The coordinate matrix is `(D, N)`: two or three rows, one column per point.

```{code-cell}
import numpy as np
import euclib as el

coords = np.array([[0.0, 1.0, 1.5],
                   [0.0, 0.0, 1.0]])
cloud = el.points(coords)

print('geometry  :', type(cloud).__name__)
print('topology  :', type(cloud.topo).__name__)
print('dimension :', cloud.dim)
print('positions :', cloud.coord_count)
print('elements  :', cloud.topo.simplex_count[0])
print('mean position:', np.asarray(coords).mean(axis=1).round(3))
```

`cloud.topo.indices` is a `(1, 3)` matrix naming all three positions. The
explicit construction says the same thing in two steps:

```{code-cell}
topology = el.VertexTopology(np.array([[0, 1, 2]]))
explicit = el.VertexSet(coords, topology)
print('same positions:', np.array_equal(np.asarray(explicit.coords),
                                        np.asarray(cloud.coords)))
print('same elements :', explicit.topo.simplex_count[0])
```

A topology naming a subset is how a cloud is restricted to some of its
positions:

```{code-cell}
part = el.points(coords, vertices=[0, 2])
print('positions in the matrix:', part.coord_count)
print('positions in the topology:', part.topo.simplex_count[0])
```

## Properties and local coordinates

A property of a point cloud has one value per position, or a leading channel
shape followed by one value per position. Here each point carries a height.
Because a point has no interior, reading a property at a position gives the
value of the nearest point.

```{code-cell}
cloud = cloud.withprop('height', np.array([0.0, 1.0, 2.0]))
print('stored      :', np.asarray(cloud['height']))
print('at the points:', np.asarray(cloud.prop('height', at=coords)))
print('nearest     :', np.asarray(cloud.prop(
    'height', at=np.array([[0.1], [0.1]]), extrap=0)))
```

`to_local` chooses the nearest point and returns a `VertexLoc`; `to_global`
turns that index back into a position.

```{code-cell}
loc = cloud.to_local(np.array([[0.5], [0.5]]))
print('local coordinate:', type(loc).__name__, np.asarray(loc.index))
print('global position :', np.asarray(cloud.to_global(loc)).ravel())
```

:::{admonition} A cloud is not a solid
:class: note
A point cloud has no interior, so containment means being one of its positions,
not lying in a region. Use a tetrahedral mesh or a grid for a region, and use a
[`TriMesh`](triangles.md) for a surface. The point cloud still supports
distance, nearest-point, and property interpolation, which is what makes it
useful as a set of samples.
:::

:::{seealso}
- [Point clouds and their properties](../examples/properties/point-clouds.md)
  for a longer example.
- [Nearest points on a triangle mesh](../examples/queries/nearest-points.md)
  and [interpolation](../examples/properties/interpolation.md) for reading
  values at positions.
- The API reference for [`VertexSet`](../api/euclib-types.md#vertexset),
  [`VertexTopology`](../api/euclib-types.md#vertextopology), and
  [`VertexLoc`](../api/euclib-types.md#vertexloc).
:::
