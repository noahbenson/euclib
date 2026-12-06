# -*- coding: utf-8 -*-
###############################################################################
# euclib/test/utils/__init__.py
#
# AI-ASSISTANCE NOTICE
# This file was written with AI assistance and has not yet been carefully
# reviewed by a human. Verify behaviour against the tests.
'''Tests for the ``euclib.utils`` subpackage.

The modules are collected wholesale by ``load_tests``: this package deliberately
carries no ``__all__``, because a hand-maintained list of test cases drifts, and
the drift is silent --- a class left out of it is a class the ``python -m
euclib.test`` entry point never loads, however it is written. ``test_suite``
checks that every test module on disk is collected.
'''

# Tests are collected by ``euclib.test.load_tests``, which discovers
# the modules under this package; nothing is re-exported here.
