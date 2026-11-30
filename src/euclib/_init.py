# -*- coding: utf-8 -*-
###############################################################################
# euclib/_init.py
#
# AI-ASSISTANCE NOTICE
# This file was written with AI assistance and has not yet been carefully
# reviewed by a human. Verify behaviour against the tests.
'''Global constants and lazy imports for ``euclib``.

This module is imported before any other ``euclib`` module. It establishes the
small amount of global state that the rest of the library assumes: the names of
the supported numeric backends, a lazy handle on the optional ``torch``
dependency, and the default interpolation settings.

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
#: schemes reproduce a smooth field more closely, but they need derivative data,
#: and a property that carries none pays for an estimate on every read ---
#: measured at about 33 ms at order 2 and 87 ms at order 3 on a 1,600-vertex
#: mesh, against about 5 ms at order 1.
default_quantitative_interp = ('polynomial', 1)

#: The number of simplices a geometry must have before it builds a spatial
#: index for its point-location searches. Below this, examining every simplex
#: --- one vectorized call over the whole mesh --- is faster than the
#: bookkeeping a subdivided search needs, which is paid per query.
#:
#: Measured on a triangulated grid mesh with 200 queries: the two are roughly
#: level between 1,500 and 2,500 triangles, and the index's advantage grows
#: from there --- 3.6 times at 7,000 triangles, 7.4 at 12,500, and 10.5 at
#: 19,600. Below the crossover it loses by up to a factor of two. The number is
#: a rough knob rather than a constant: it depends on how many positions are
#: asked about and on the shape of the elements.
spatial_index_min_items = 2048


# Optional torch #############################################################

_torch = None
_torch_tested = False

def is_tensor(value, /):
    '''Determines whether a value is a PyTorch tensor.'''
    torch = checktorch()
    return torch is not None and isinstance(value, torch.Tensor)


def checktorch():
    '''Returns the ``torch`` module if it can be imported and ``None`` otherwise.

    The result is cached, so the import is attempted at most once per process.
    Importing ``euclib`` never imports ``torch`` on its own; this function is
    how the rest of the library obtains it on demand.

    Returns
    -------
    module or None
        The ``torch`` module, or ``None`` if it is not installed.
    '''
    global _torch, _torch_tested
    if not _torch_tested:
        _torch_tested = True
        try:
            import torch
            _torch = torch
        except ImportError:
            _torch = None
    return _torch
