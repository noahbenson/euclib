# -*- coding: utf-8 -*-
###############################################################################
# euclib/test/test_docs.py
#
# AI-ASSISTANCE NOTICE
# This file was written with AI assistance and has not yet been carefully
# reviewed by a human. Verify behaviour against the tests.
'''Tests that ``euclib``'s documentation is valid.

Every public object's docstring must parse as NumPy-style documentation, its
summary must exist, it must document the parameters its signature takes, and its
sections must appear in the order Sphinx and numpydoc expect.

This is a port of ``immlib``'s test of the same name, which is why the walk is
over every module and every public member rather than over the names a package
exports: a docstring that nothing imports is still documentation, and euclib's
own defects of this kind were in places a namespace-only walk does not reach.

Two differences from immlib's version are worth naming. euclib's docstrings use
only the standard NumPy sections --- a ``@calc`` documents its inputs as
parameters and its outputs in ``Returns`` --- so the ``CALC_DOC_SECTIONS`` hook
immlib needs does not apply. And two of euclib's public kernels are not
functions but instances of a registry class that wraps one, so the walk follows
``callable`` rather than ``inspect.isfunction``; the instances answer for their
signatures because ``Kernel`` carries ``__signature__``.

Two contracts here go beyond the port: immlib's walk yields an object only if it
already has a docstring, so its test cannot report a *missing* one.
``test_every_exported_callable_is_documented`` checks that directly, and
``test_the_walk_reaches_what_it_should`` keeps it from passing because the walk
found nothing.
'''

# Dependencies ###############################################################

from __future__ import annotations

import inspect
import pathlib
from importlib import import_module
from types import ModuleType
from unittest import TestCase

from docshare import DocShareError, docparse, docwrap


# Collecting the public surface ##############################################

def euclib_modules():
    '''Yields every module of the ``euclib`` package except the tests.'''
    import pkgutil
    import euclib
    yield euclib
    for found in pkgutil.walk_packages(euclib.__path__, 'euclib.'):
        if '.test' in found.name:
            continue
        try:
            yield import_module(found.name)
        except ImportError:                  # pragma: no cover - optional
            continue


def _documented_value(value, /):
    '''Returns the object to read a docstring from, or ``None``.

    A property's docstring belongs to its getter; a classmethod's or
    staticmethod's to the function inside; and a kernel's to the instance
    itself, which carries the docstring of the implementation it dispatches to.
    '''
    if isinstance(value, property):
        return value.fget
    if isinstance(value, (staticmethod, classmethod)):
        return value.__func__
    return value


def _is_public_member(value, /):
    '''Determines whether a module member is one this test is answerable for.

    Functions and classes, and the callable instances that euclib's kernel
    registry produces. A value that is not callable --- a constant, a module
    that was imported for convenience --- is not documentation and is skipped.
    '''
    if isinstance(value, ModuleType) or inspect.isbuiltin(value):
        return False
    if inspect.isfunction(value) or inspect.isclass(value):
        return True
    return callable(value)


def public_objects():
    '''Yields ``(name, object)`` for every public object that has a docstring.

    Classes are walked as well as modules, so a method's docstring is checked
    along with its class's. An object is yielded only for a docstring of its
    own: ``euclib`` is answerable for the documentation it writes, not for what
    it inherits.
    '''
    seen = set()

    def members(obj, qualname):
        for (name, value) in vars(obj).items():
            if name.startswith('_'):
                continue
            value = _documented_value(value)
            if not _is_public_member(value):
                continue
            if getattr(value, '__module__', '') and not str(
                    value.__module__).startswith('euclib'):
                continue
            if id(value) in seen:
                continue
            seen.add(id(value))
            if value.__doc__ and value.__doc__.strip():
                yield (f'{qualname}.{name}', value)
            if inspect.isclass(value):
                yield from members(value, f'{qualname}.{name}')

    for module in euclib_modules():
        yield from members(module, module.__name__)


# Tests ######################################################################

class TestDocs(TestCase):
    '''The validity of euclib's own documentation.'''

    def test_docstrings_parse(self):
        '''Every public docstring parses as NumPy-style documentation.'''
        count = 0
        for (name, obj) in public_objects():
            with self.subTest(name=name):
                try:
                    doc = docparse(obj, format='numpy')
                except DocShareError as e:
                    self.fail(f"{name}: {type(e).__name__}: {e}")
                self.assertTrue(doc.summary, f"{name} has no summary line")
                count += 1
        # Guard against the collection silently finding nothing.
        self.assertGreater(count, 100)

    def test_docstrings_match_signatures(self):
        '''Every public docstring documents parameters that exist.

        A parameter a function takes from ``**kwargs`` is documented
        deliberately although the signature does not name it, so for a function
        that has a ``**kwargs`` the documented extras are declared with
        ``extraparam`` rather than reported. A function without one has nowhere
        for an extra name to come from, so it is reported.
        '''
        for (name, obj) in public_objects():
            if not (inspect.isfunction(obj) or callable(obj)):
                continue
            if inspect.isclass(obj):
                continue
            with self.subTest(name=name):
                try:
                    docwrap(format='numpy', extraparam=self._kwargs_params(obj))(obj)
                except (DocShareError, TypeError, ValueError) as e:
                    # A builtin or a class without an inspectable signature has
                    # no contract to hold it to.
                    if isinstance(e, (TypeError, ValueError)):
                        continue
                    self.fail(f"{name}: {type(e).__name__}: {e}")

    @staticmethod
    def _kwargs_params(obj):
        '''Returns the parameters ``obj`` documents that its signature does not
        name, when it has a ``**kwargs`` for them to come from.'''
        try:
            sig = inspect.signature(obj)
        except (TypeError, ValueError):       # pragma: no cover
            return ()
        params = sig.parameters
        if not any(p.kind is p.VAR_KEYWORD for p in params.values()):
            return ()
        doc = docparse(obj, format='numpy')
        section = doc.section('parameters')
        if section is None:
            return ()
        return tuple(nm for item in section.items for nm in item.names
                     if nm not in params)

    def test_sections_are_in_numpy_order(self):
        '''Parameters precedes Returns in every public docstring.

        Sphinx and numpydoc both expect the standard order, and a section
        written in the wrong place reads as though the object had no such
        section at all.
        '''
        order = ('Parameters', 'Returns', 'Raises')
        for (name, obj) in public_objects():
            doc = inspect.getdoc(obj)
            positions = [(doc.find(f'{s}\n{"-" * len(s)}'), s) for s in order]
            positions = [(i, s) for (i, s) in positions if i >= 0]
            with self.subTest(name=name):
                self.assertEqual(
                    positions, sorted(positions),
                    f"{name}'s sections are out of order:"
                    f" {[s for (_, s) in positions]}")

    def test_every_exported_callable_is_documented(self):
        '''Every callable the library exports has a docstring.

        This is the one contract the walk above cannot state, because it yields
        only the objects that already have a docstring.
        '''
        modules = ('euclib', 'euclib.abc', 'euclib.types', 'euclib.utils',
                   'euclib.ops')
        for module_name in modules:
            module = import_module(module_name)
            for name in module.__all__:
                obj = getattr(module, name)
                if isinstance(obj, ModuleType) or not callable(obj):
                    continue
                with self.subTest(name=f'{module_name}.{name}'):
                    self.assertTrue(
                        obj.__doc__ and obj.__doc__.strip(),
                        f"{module_name}.{name} has no docstring")

    def test_the_examples_in_the_docstrings_run(self):
        '''Every example a docstring gives produces what it says.

        An example that is not run is an example that is wrong eventually: the
        behavior it demonstrates changes and the text does not. This is the
        only place the docstrings' examples are run, and there are few of them,
        which is why the guard below is that at least one was found rather than
        that many were.
        '''
        import contextlib
        import doctest
        import io

        class SafeFinder(doctest.DocTestFinder):
            '''A finder that treats an uninspectable value as not a routine.

            ``doctest`` asks every module value whether it is a function or a
            class, which unwraps it and so reads ``__wrapped__``. A lazy proxy
            such as ``immlib.util._numeric.torch`` imports its package on that
            read and raises when the package is absent. A value that cannot be
            inspected carries no examples, so it is skipped rather than ending
            the walk over the module.
            '''

            def _is_routine(self, obj, /):
                try:
                    return super()._is_routine(obj)
                except Exception:
                    return False

        finder = SafeFinder()
        attempted = 0
        for module in euclib_modules():
            # doctest reports to stdout, including that a module had no
            # examples at all; only what a failure says is worth keeping.
            report = io.StringIO()
            runner = doctest.DocTestRunner()
            with contextlib.redirect_stdout(report):
                for test in finder.find(module):
                    runner.run(test)
            attempted += runner.tries
            if runner.failures:
                self.fail(f"{module.__name__}: {runner.failures} of"
                          f" {runner.tries} examples failed:\n"
                          f"{report.getvalue()}")
        self.assertGreater(attempted, 0, "no docstring examples were found")

    def test_the_walk_reaches_what_it_should(self):
        '''The collection finds the objects it is meant to check.

        A test that silently examines nothing passes, so the walk is held to
        the kinds of object it is meant to reach: a method, a calc, a loc type,
        and the kernels, which are callable instances rather than functions and
        are the reason the walk follows ``callable``. Names are matched by
        their ending, because a name is qualified by the module the walk found
        the object in, and several modules hold the same object.
        '''
        found = dict(public_objects())

        def endings(suffix):
            return [name for name in found if name.endswith(suffix)]

        for suffix in ('.withprop', '.proc_coords', '.kernel', '.positions_of',
                       '.GridLoc3'):
            with self.subTest(suffix=suffix):
                self.assertTrue(endings(suffix),
                                f"no docstring was collected for {suffix!r}")
        self.assertTrue(any('proc_' in name for name in found),
                        "no calc docstring was collected")


class TestTheDocumentationLinks(TestCase):
    '''Every page is in the contents, and every link resolves to one of them.

    A page is either a Markdown file or a notebook: the narrative is Markdown
    and the code apologia is notebooks. MyST resolves a link to another page only
    if that page is *in the table of contents*. One that is not is treated as a
    stray file, copied into the build under a hashed name, and linked that way
    --- so a page that exists but was never added to ``myst.yml`` is two faults
    at once: it cannot be reached from the navigation, and every link to it
    comes out as ``build/<truncated-name>-<hash>.md``.

    That is what happened here: eight pages, every one of them written during
    the interpolation work, linked from their neighbours and absent from the
    contents. The Clough-Tocher page's link to Powell-Sabin is where it showed.
    Nothing caught it, because a link that resolves to the wrong thing is not a
    link that fails --- it renders, and looks like a link, and goes somewhere
    useless.
    '''

    #: The suffixes of the files MyST treats as pages.
    PAGE_SUFFIXES = ('.md', '.ipynb')

    def _root(self, /):
        from pathlib import Path
        root = Path(__file__).resolve().parents[3] / 'docs' / 'euclib'
        if not root.exists():
            self.skipTest("the docs checkout is not present")
        return root

    def _listed(self, entries, /):
        '''Every file named by a table of contents, at any depth.'''
        from pathlib import Path
        for one in entries or []:
            if isinstance(one, dict):
                yield from self._listed(one.get('children'))
                if 'file' in one:
                    yield Path(one['file']).as_posix()
            else:
                yield Path(one).as_posix()

    def _contents(self, /):
        import yaml
        config = yaml.safe_load((self._root() / 'myst.yml').read_text(encoding='utf-8'))
        return set(self._listed(config['project']['toc']))

    def _pages(self, /):
        root = self._root()
        return {p for p in root.rglob('*')
                if p.suffix in self.PAGE_SUFFIXES
                and not any(part in {'_build', '.ipynb_checkpoints'}
                            for part in p.relative_to(root).parts)}

    @staticmethod
    def _text(page, /):
        '''The prose of a page: the file, or a notebook's Markdown cells.'''
        if page.suffix != '.ipynb':
            return page.read_text(encoding='utf-8')
        import json
        data = json.loads(page.read_text(encoding='utf-8'))
        return '\n'.join(
            ''.join(cell.get('source', []))
            for cell in data.get('cells', [])
            if cell.get('cell_type') == 'markdown')

    def test_every_page_is_in_the_table_of_contents(self):
        '''Which is what makes it a document rather than a stray file.'''
        root = self._root()
        listed = self._contents()
        on_disk = {p.relative_to(root).as_posix() for p in self._pages()}
        # The API-reference pages and the index are written by
        # docs/generate_api.py during the build, so they are named in the
        # contents and absent from a fresh checkout.
        generated = {one for one in listed
                     if one.startswith('api/') or one == 'api.md'}
        with self.subTest(fault='on disk but not in the contents'):
            self.assertEqual(sorted(on_disk - listed - generated), [])
        with self.subTest(fault='in the contents but not on disk'):
            self.assertEqual(sorted(listed - on_disk - generated), [])

    def test_every_link_to_a_page_resolves_to_one_in_the_contents(self):
        '''Both halves of it: the file has to exist, and MyST has to know it.

        The second is the one that goes wrong quietly. A link to a page that is
        not in the contents still *renders* --- as a link to a hashed copy of
        the file under ``build/`` --- so nothing is obviously broken and the
        reader lands somewhere useless.

        The API-reference pages are written by ``docs/generate_api.py`` during
        the docs build, so a fresh checkout has links to them without the files;
        those targets are allowed to be absent, as in the contents test above.
        '''
        import re
        root = self._root()
        listed = self._contents()
        generated = {one for one in listed
                     if one.startswith('api/') or one == 'api.md'}
        pattern = re.compile(r'!?\[[^\]]*\]\(([^)]+)\)')
        for page in sorted(self._pages()):
            text = re.sub(r'```.*?```', '', self._text(page), flags=re.S)
            for target in pattern.findall(text):
                (path, _, _) = target.partition('#')
                if not path or '://' in path:
                    continue
                if not path.endswith(self.PAGE_SUFFIXES):
                    continue
                resolved = (page.parent / path).resolve()
                rel = resolved.relative_to(root.resolve()).as_posix()
                with self.subTest(page=page.relative_to(root).as_posix(),
                                  links_to=target):
                    if not resolved.exists() and rel in generated:
                        continue
                    self.assertTrue(resolved.exists(), f"{target} is not a file")
                    self.assertIn(rel, listed,
                                  f"{target} is not in the table of contents, so"
                                  f" MyST will link a hashed copy of it under"
                                  f" build/ rather than the page")

class TestTheAIWarning(TestCase):
    '''That every page says it was written with AI assistance.

    Every page carries the warning, including the overviews and the generated
    API index. The sole exception is the verbatim MIT license text, which is
    not prose this project wrote.
    '''

    #: Pages that are legal text rather than project prose.
    EXEMPT = {'license.md'}

    def _pages(self):
        here = pathlib.Path(__file__).resolve().parents[3] / 'docs' / 'euclib'
        if not here.exists():
            self.skipTest("the docs checkout is not present")
        return {p.relative_to(here).as_posix(): p
                for p in here.rglob('*.md') if '_build' not in p.parts}

    def test_every_page_warns(self):
        pages = self._pages()
        self.assertGreater(len(pages), 40, "the walk is not looking where they are")
        for (rel, path) in sorted(pages.items()):
            if rel in self.EXEMPT:
                continue
            with self.subTest(page=rel):
                text = path.read_text(encoding='utf-8')
                self.assertIn('written with AI assistance', text,
                              f"{rel} does not say it was written with AI"
                              f" assistance")

