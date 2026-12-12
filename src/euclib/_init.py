# -*- coding: utf-8 -*-
###############################################################################
# euclib/_init.py
#
# AI-ASSISTANCE NOTICE [REVIEWED]
# This file was written with AI assistance, but it has been carefully checked
# and edited by the library's author. (2026-12-10)

'''Global constants for ``euclib``.

This module is imported before any other ``euclib`` module. It establishes the
small amount of global state that the rest of the library assumes: the names of
the supported numeric backends and the default interpolation settings.

Nothing in this module imports another ``euclib`` module.
'''

# Dependencies ###############################################################

from __future__ import annotations


# Backends ###################################################################

#: The concrete numeric backends that ``euclib`` supports. A ``backend`` of
#: ``None`` means "use whatever backend the data already uses"; an explicit
#: backend means "convert the data to that backend".
backend_names = ('numpy', 'torch')

#: The interpolation that a quantitative property uses when its metadata leaves
#: it unspecified. Linear is the default for 1.0: the quadratic and cubic
#: schemes reproduce a smooth field more closely, but they need derivative
#: data, and a property that carries none has its gradients estimated. (Though
#: this estimate is : built once per geometry and cached rather than on every
#: read.)
default_quantitative_interp = ('polynomial', 1)

#: The number of simplices a geometry must have before it builds a spatial
#: index for its point-location searches. Below this, examining every simplex
#: --- one vectorized call over the whole mesh --- is faster than the
#: bookkeeping a subdivided search needs, which is paid per query.
spatial_index_min_items = 2048
