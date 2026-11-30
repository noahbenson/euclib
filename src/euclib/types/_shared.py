# -*- coding: utf-8 -*-
###############################################################################
# euclib/types/_shared.py
#
# AI-ASSISTANCE NOTICE
# This file was written with AI assistance and has not yet been carefully
# reviewed by a human. Verify behaviour against the tests.
'''The small helpers the two split-triangle elements share.

Both elements name a triangle's other corners the same way and allocate a
backend-matched vector of zeros the same way. Nothing here is specific to
Clough-Tocher or Powell-Sabin.
'''

# Dependencies ###############################################################

from __future__ import annotations

import immlib.math as im
from immlib import quant


# Helpers ####################################################################

def zeros_of(like, count, /):
    """``count`` zeros in the backend of ``like``."""
    return im.mag(quant(like).new_zeros((count,)))


def neighbours_of(vertex, /):
    """The other two corners of a triangle, in increasing order."""
    return tuple(x for x in range(3) if x != vertex)
