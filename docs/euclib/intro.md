# `euclib`: Data in 2D and 3D Euclidean Space

:::{admonition} Warning: This page was written with AI assistance.
:class: warning

This page was written using AI assistance and has not yet been carefully
reviewed by a human. Its code runs and its claims are checked against the test
suite, but a person has not read it end to end. Treat it as an unreviewed draft:
verify the behaviour you depend on against the API reference and the tests, and
report anything that looks wrong.
:::

`euclib` is a Python library for tracking data associated with 2D and 3D
Euclidean geometric space. It represents points, line segments and curves,
triangle meshes and surfaces, tetrahedral meshes and volumes, prism meshes,
grid-based images, and voxel/pixel images; it transforms and interpolates
properties between those representations; and it calculates basic geometric
quantities such as distances and nearest positions.

`euclib`'s defining commitments are that its data are **immutable**, that its
computations are **lazy** and cached, and that the values attached to a
geometry are first-class **properties** that travel with the geometry and can be
sampled from any other geometry that shares its space.

Start with the [introduction](intro/about.md), try the [getting-started
guide](intro/getting-started.md), or go straight to the [example
gallery](examples/index.md).
