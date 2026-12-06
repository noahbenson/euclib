# -*- coding: utf-8 -*-
###############################################################################
# euclib/test/__main__.py
#
# AI-ASSISTANCE NOTICE
# This file was written with AI assistance and has not yet been carefully
# reviewed by a human. Verify behaviour against the tests.
'''Runs the ``euclib`` unit tests via ``python -m euclib.test``.

This runs the *whole* suite, which is what it is for. To run part of it, use
``unittest``, which resolves a dotted name properly::

    python -m unittest euclib.test.test_suite
    python -m unittest euclib.test.test_suite.TestTheShapeOfACalc
    python -m unittest euclib.test.test_suite.TestTheShapeOfACalc.test_a_case

Passing a name here does not work and does not say so. The runner below hands
``unittest.main`` the package as its *module*, so a name it is given is looked
for *inside* that package: ``euclib.test.test_suite`` asks for an attribute
``euclib`` of ``euclib.test``, which fails with ``module 'euclib.test' has no
attribute 'euclib'`` and runs a single failing test. That reads as a failure of
whatever was being checked rather than of the way it was asked for, which is
exactly how it misled once.
'''

# Dependencies ###############################################################

from __future__ import annotations

import sys


# Testing ####################################################################

def run_tests(module='euclib.test', verbosity=2, **kwargs):
    '''Runs every ``euclib`` unit test.

    Parameters
    ----------
    module : str or module, optional
        The module whose tests are run. The default is ``'euclib.test'``.
    verbosity : int, optional
        The verbosity passed to the test runner. The default is ``2``.
    **kwargs
        Additional keyword arguments passed to ``unittest.main``.

    Returns
    -------
    unittest.result.TestResult
        The result of the test run.
    '''
    from unittest import main
    return main(module, verbosity=verbosity, exit=False, **kwargs).result


def main_status(result, /):
    '''The process status a finished test run asks for.

    Parameters
    ----------
    result : unittest.result.TestResult
        The result of the test run.

    Returns
    -------
    int
        ``0`` when every test passed or was skipped, ``1`` otherwise.
    '''
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    sys.exit(main_status(run_tests()))
