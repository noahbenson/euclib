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
# Paths: `SegPath` and `SegTopology`

:::{admonition} Warning: This page was written with AI assistance.
:class: warning

This page was written using AI assistance and has not yet been carefully
reviewed by a human. Its code runs and its claims are checked against the test
suite, but a person has not read it end to end. Treat it as an unreviewed draft:
verify the behaviour you depend on against the API reference and the tests, and
report anything that looks wrong.
:::

A `SegPath` is a collection of straight segments. Its topology, `SegTopology`,
stores a `(2, M)` corner matrix: one row for each segment's first corner and one
for its second. The segments may form a chain, a set of separate pieces, or a
closed loop, and the topology does not require them to be connected.

:::{admonition} What this demonstrates
:class: tip
- `euclib.segpath(coords)`, which joins consecutive coordinates into a chain.
- Building a path explicitly from a `SegTopology`, and using a topology whose
  segments are not a single chain.
- Lengths: the `measures` field and the `length` convenience field.
- Reading a position along a path as a `SegLoc` and converting it back.
:::

## A chain

The one-line constructor connects the coordinates in the order they are given.
Three points give two segments.

```{code-cell}
import numpy as np
import euclib as el

coords = np.array([[0.0, 1.0, 1.0],
                   [0.0, 0.0, 1.0]])
path = el.segpath(coords)

print('geometry :', type(path).__name__)
print('topology :', type(path.topo).__name__)
print('positions:', path.coord_count)
print('segments :', path.topo.simplex_count[1])
print('lengths  :', np.asarray(path.measures))
print('length   :', float(np.sum(path.measures)))
```

The explicit topology names each segment's two corners. This one is the same
chain:

```{code-cell}
topology = el.SegTopology(np.array([[0, 1], [1, 2]]))
explicit = el.SegPath(coords, topology)
print('same segments:', explicit.topo.simplex_count[1])
print('same length  :', float(np.sum(explicit.measures)))
```

A topology can also hold segments that do not form a chain. Here two segments
share no coordinate, so the result is two separate pieces:

```{code-cell}
apart_coords = np.array([[0.0, 1.0, 5.0, 6.0],
                         [0.0, 0.0, 0.0, 0.0]])
apart = el.SegPath(apart_coords, el.SegTopology(np.array([[0, 1], [2, 3]])))
print('segments:', apart.topo.simplex_count[1],
      'total length:', float(np.sum(apart.measures)))
```

## Positions along a path

A `SegLoc` names a segment and one barycentric weight: 1 at the segment's first
corner and 0 at its second. A position halfway along the first segment is
therefore index 0 with weight 0.5.

```{code-cell}
loc = path.to_local(np.array([[0.5], [0.0]]))
print('segment index:', np.asarray(loc.index))
print('weight        :', np.asarray(loc.weight).ravel())
print('back to space :', np.asarray(path.to_global(loc)).ravel())
```

The path's `centroid` is the length-weighted mean of the segment centres, not the
mean of the coordinates.

```{code-cell}
print('centroid:', np.asarray(path.centroid).round(3))
```

## Properties

A coordinate property has one value per corner, with any channel dimensions
leading. The default interpolation for quantitative values is linear along the
segment, so reading between two corners blends them.

```{code-cell}
path = path.withprop('t', np.array([0.0, 1.0, 2.0]))
print('at the corners :', np.asarray(path['t']))
print('halfway        :', float(path.prop(
    't', at=np.array([[0.5], [0.0]]))[0]))
```

:::{seealso}
- [Circular arcs](../examples/primitives/circular-arcs.md) and
  [circles and ellipses](../examples/primitives/circles-and-ellipses.md) for
  paths built from many short segments.
- [Geodesic distance](../examples/surfaces/geodesic.md) and
  [path intersections](../examples/intersections/path-path.md) for operations
  that use a path's connectivity.
- The API reference for [`SegPath`](../api/euclib-types.md#segpath),
  [`SegTopology`](../api/euclib-types.md#segtopology), and
  [`SegLoc`](../api/euclib-types.md#segloc).
:::
