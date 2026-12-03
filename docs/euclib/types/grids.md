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
# Grids: `Grid` and `GridTopology`

:::{admonition} Warning: This page was written with AI assistance.
:class: warning

This page was written using AI assistance and has not yet been carefully
reviewed by a human. Its code runs and its claims are checked against the test
suite, but a person has not read it end to end. Treat it as an unreviewed draft:
verify the behaviour you depend on against the API reference and the tests, and
report anything that looks wrong.
:::

A `Grid` is an image: a rectangular array of cells laid out in space. Unlike the
simplex geometries, it does not store a coordinate for every corner. It stores
the shape of the array in a `GridTopology` and an affine matrix that maps an
integer index to a cell's position; a cell with index `(i, j)` sits at the
affine's image of `(i, j)`, and the data attached to the grid is an array of the
same shape.

:::{admonition} What this demonstrates
:class: tip
- `euclib.grid(shape, affine)`, and the `origin`, `spacing`, and `bbox` it
  reports.
- That a grid's index names a cell's *center*, so its region starts half a step
  before the first center.
- Attaching an image-shaped property and reading a value at a cell.
- Converting a grid's cells to a triangle or tetrahedral mesh.
:::

## The shape and the affine

Create a grid of 2 by 3 cells whose first cell's center is at the origin in
index space: a step of 2 along `x`, a step of 3 along `y`, and the first cell's
center at `(1, -2)`.

```{code-cell}
import numpy as np
import euclib as el

affine = np.array([[2.0, 0.0, 1.0],
                   [0.0, 3.0, -2.0],
                   [0.0, 0.0, 1.0]])
grid = el.grid((2, 3), affine)

print('geometry  :', type(grid).__name__)
print('topology  :', type(grid.topo).__name__)
print('dimension :', grid.dim)
print('shape     :', grid.shape)
print('cells     :', grid.coord_count)
print('origin    :', np.asarray(grid.origin))
print('spacing   :', np.asarray(grid.spacing))
```

The origin is half a step before the first center along each axis, because a
cell's index names its center and the cell extends half a step on every side.
The `bbox` reports the region the whole grid covers.

```{code-cell}
print('bbox:', np.asarray(grid.bbox))
```

## Properties are images

A grid property has the grid's shape: one value per cell, with any channel
dimensions leading. Reading at a cell's center gives that cell's value.

```{code-cell}
values = np.arange(6.0).reshape(2, 3)
grid = grid.withprop('value', values)
print('property:', np.asarray(grid['value']))
print('at cell (0, 0):', float(grid.prop(
    'value', at=grid.topo.Loc(sx=np.array([0.0]), sy=np.array([0.0])))[0]))
```

## Cells as meshes

A two-dimensional grid can be converted to a triangle mesh and a
three-dimensional grid to a tetrahedral mesh. The conversion uses the grid's
corners, so the result has more positions than the grid has cells.

```{code-cell}
triangles = grid.to_trimesh()
print('triangles:', triangles.topo.simplex_count[2],
      'area:', float(np.sum(triangles.measures)))

volume = el.grid((2, 2, 2)).to_tetmesh()
print('tetrahedra:', volume.topo.simplex_count[3],
      'volume:', float(np.sum(volume.measures)))
```

:::{admonition} An index is a cell center
:class: note
An index names the center of the cell it numbers, not its corner. The region of
a cell therefore runs from half a step before its center to half a step after,
and the grid's origin is the corner of the first cell. The
[design page](../intro/design.md) records the convention and the operations
that depend on it.
:::

:::{seealso}
- [Image grids from an array and an affine](../examples/grids/grids-from-arrays.md)
  for properties and drawing.
- [Grid cells as triangles and tetrahedra](../examples/grids/grid-cells-as-meshes.md)
  for the conversion in more detail.
- [Integrating a vector field](../examples/grids/streamlines.md) and
  [rasterizing a path](../examples/grids/rasterizing-paths.md) for operations
  that read a grid.
- The API reference for [`Grid`](../api/euclib-types.md#grid),
  [`GridTopology`](../api/euclib-types.md#gridtopology), and
  [`GridLoc1`/`GridLoc2`/`GridLoc3`](../api/euclib-types.md#gridloc1).
:::
