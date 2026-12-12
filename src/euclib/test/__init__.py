# -*- coding: utf-8 -*-
###############################################################################
# euclib/test/__init__.py
#
# AI-ASSISTANCE NOTICE [REVIEWED]
# This file was written with AI assistance, but it has been carefully checked
# and edited by the library's author. (2026-12-11)

'''The unit tests for the ``euclib`` library.

The tests use the standard library's ``unittest`` framework and mirror the
structure of the package itself: ``euclib.test.abc`` tests ``euclib.abc``, and
so on. They are run with ``python -m euclib.test``, which is what the workflow
uses.
'''


# Dependencies ###############################################################

from __future__ import annotations

import pathlib
from unittest import TestLoader


# Collection #################################################################

HERE = pathlib.Path(__file__).parent

def load_tests(loader, tests, pattern, /):
    '''Collects every test module under this package, once.

    Parameters
    ----------
    loader : unittest.TestLoader
        The loader doing the collecting.
    tests : unittest.TestSuite
        The tests collected so far.
    pattern : str or None
        The filename pattern to discover by.

    Returns
    -------
    unittest.TestSuite
        The whole suite.
    '''
    # The top level is the directory the *package* sits in, so that modules are
    # named ``euclib.test.types.test_ct`` rather than ``test.types.test_ct`` --
    # a module's name is its identity, and two spellings of one module are two
    # modules to the loader.
    return loader.discover(
        str(HERE),
        pattern=(pattern or 'test_*.py'),
        top_level_dir=str(HERE.parent.parent))


# Exports ####################################################################

__all__ = ('load_tests',)
