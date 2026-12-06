# -*- coding: utf-8 -*-
###############################################################################
# euclib/test/utils/test_hash.py
#
# AI-ASSISTANCE NOTICE
# This file was written with AI assistance and has not yet been carefully
# reviewed by a human. Verify behaviour against the tests.
'''Tests for the ``euclib.utils._hash`` module.'''

# Dependencies ###############################################################

from __future__ import annotations

from unittest import TestCase, skipUnless

from numpy import array, zeros

from euclib.utils import content_hash, values_equal
from euclib._init import checktorch


# Tests ######################################################################

class TestContentHash(TestCase):
    '''Tests for ``content_hash``.'''

    def test_equal_arrays_hash_equal(self):
        a = array([[0., 1.], [2., 3.]])
        b = array([[0., 1.], [2., 3.]])
        self.assertNotEqual(id(a), id(b))
        self.assertEqual(content_hash(a), content_hash(b))

    def test_unequal_arrays_hash_differently(self):
        a = array([[0., 1.], [2., 3.]])
        b = array([[0., 1.], [2., 4.]])
        self.assertNotEqual(content_hash(a), content_hash(b))

    def test_shape_and_dtype_matter(self):
        a = zeros((2, 3))
        b = zeros((3, 2))
        self.assertNotEqual(content_hash(a), content_hash(b))
        self.assertNotEqual(content_hash(zeros(3, dtype='i8')),
                            content_hash(zeros(3, dtype='f8')))

    def test_scalars_and_sequences(self):
        self.assertEqual(content_hash(7), content_hash(7))
        self.assertEqual(content_hash((1, 2, 3)), content_hash((1, 2, 3)))
        self.assertNotEqual(content_hash((1, 2, 3)), content_hash([1, 2, 3]))

    def test_mappings_are_order_independent(self):
        a = {'x': array([1., 2.]), 'y': array([3., 4.])}
        b = {'y': array([3., 4.]), 'x': array([1., 2.])}
        self.assertEqual(content_hash(a), content_hash(b))

    def test_nested_structures(self):
        a = {'p': [array([[0., 1.]]), (1, 2)]}
        b = {'p': [array([[0., 1.]]), (1, 2)]}
        self.assertEqual(content_hash(a), content_hash(b))
        c = {'p': [array([[0., 2.]]), (1, 2)]}
        self.assertNotEqual(content_hash(a), content_hash(c))

    def test_quantities(self):
        pint = __import__('pint')
        ureg = pint.UnitRegistry()
        a = 5 * ureg.meter
        b = 5 * ureg.meter
        c = 5 * ureg.second
        self.assertEqual(content_hash(a), content_hash(b))
        self.assertNotEqual(content_hash(a), content_hash(c))

    @skipUnless(checktorch() is not None, 'torch is not installed')
    def test_tensors(self):
        torch = checktorch()
        a = torch.zeros((2, 2))
        b = torch.zeros((2, 2))
        c = torch.ones((2, 2))
        self.assertEqual(content_hash(a), content_hash(b))
        self.assertNotEqual(content_hash(a), content_hash(c))

    @skipUnless(checktorch() is not None, 'torch is not installed')
    def test_tensors_in_mappings(self):
        torch = checktorch()
        a = {'p': torch.zeros((2, 2))}
        b = {'p': torch.zeros((2, 2))}
        self.assertEqual(content_hash(a), content_hash(b))


class TestValuesEqual(TestCase):
    '''Tests for ``values_equal``.'''

    def test_arrays_compare_by_content(self):
        # `==` on arrays yields an array; the function must return a bool.
        self.assertIs(values_equal(array([1., 2.]), array([1., 2.])), True)
        self.assertIs(values_equal(array([1., 2.]), array([1., 3.])), False)
        self.assertIs(values_equal(zeros((2, 3)), zeros((3, 2))), False)

    def test_mappings_of_arrays_compare_by_content(self):
        # A dict of arrays cannot be compared with `==` directly: the values
        # compare to arrays, which have no truth value. The comparison is
        # recursive, as the hash is.
        a = {'x': array([1., 2.]), 'y': array([[3., 4.]])}
        b = {'y': array([[3., 4.]]), 'x': array([1., 2.])}
        self.assertTrue(values_equal(a, b))
        self.assertFalse(values_equal(a, {'x': array([1., 2.]),
                                          'y': array([[3., 5.]])}))
        self.assertFalse(values_equal(a, {'x': array([1., 2.])}))

    def test_sequences_of_arrays_compare_by_content(self):
        a = [array([1., 2.]), (array([[3.]]), 4)]
        b = [array([1., 2.]), (array([[3.]]), 4)]
        self.assertTrue(values_equal(a, b))
        self.assertFalse(values_equal(a, [array([1., 2.]), 4]))
        # A tuple and a list with the same elements are different content,
        # which is also how they hash.
        self.assertFalse(values_equal((array([1.]),), [array([1.])]))

    def test_a_container_is_not_a_plain_value(self):
        # A container is not its contents: a mapping is not a sequence, and a
        # sequence is not one of its elements.
        self.assertFalse(values_equal({'x': 1}, [1]))
        self.assertFalse(values_equal([1, 2], 3))

    def test_nested_containers_agree_with_the_hash(self):
        # The equality is the relation the hash represents, so equal nested
        # containers must hash equally.
        pairs = [
            ({'p': [array([[0., 1.]]), (1, 2)]},
             {'p': [array([[0., 1.]]), (1, 2)]}),
            ([{'u': array([1.]), 'v': 2}], [{'v': 2, 'u': array([1.])}]),
        ]
        for (a, b) in pairs:
            self.assertTrue(values_equal(a, b))
            self.assertEqual(content_hash(a), content_hash(b))
        self.assertFalse(values_equal({'p': [array([[0., 2.]]), (1, 2)]},
                                      {'p': [array([[0., 1.]]), (1, 2)]}))
