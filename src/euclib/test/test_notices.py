# -*- coding: utf-8 -*-
###############################################################################
# euclib/test/test_notices.py
#
# AI-ASSISTANCE NOTICE
# This file was written with AI assistance and has not yet been carefully
# reviewed by a human. Verify behaviour against the tests.
'''Tests that every file says it was written with AI assistance.

The project's release policy is that each source, test, C, script, README, and
documentation file carries the notice, and that every Python file has a module
docstring. The check is deliberately on the *header region* of each file: a
notice mentioned in the body --- in this test's own assertion, for example ---
does not count.
'''

# Dependencies ###############################################################

from __future__ import annotations

import ast
import pathlib
from unittest import TestCase

import euclib


# Constants ##################################################################

#: The two phrases every notice carries. They are separate because the notice
#: is wrapped across comment lines. The test checks the header region only, so
#: this file's own assertions do not count as a notice.
PHRASE = 'written with AI assistance'
REVIEWED = 'reviewed by a human'

#: The files that are not this project's prose. The license is verbatim legal
#: text; the figures are binary and generated.
EXEMPT_PAGES = {'license.md'}


class TestEveryFileNotices(TestCase):
    '''The AI-assistance notice and module docstrings.'''

    def _package(self):
        return pathlib.Path(euclib.__file__).resolve().parent

    def _repo(self):
        root = self._package().parents[1]
        return root if (root / 'docs').is_dir() else None

    def _python_files(self):
        for path in sorted(self._package().rglob('*.py')):
            if '__pycache__' not in path.parts:
                yield path

    def test_every_python_file_has_a_notice(self):
        scanned = 0
        for path in self._python_files():
            scanned += 1
            with self.subTest(file=str(path.relative_to(self._package()))):
                header = '\n'.join(path.read_text().splitlines()[:20])
                self.assertIn(PHRASE, header)
                self.assertIn(REVIEWED, header)
        self.assertGreater(scanned, 80, "the walk is not looking where it should")

    def test_every_python_file_has_a_module_docstring(self):
        for path in self._python_files():
            with self.subTest(file=str(path.relative_to(self._package()))):
                tree = ast.parse(path.read_text(), filename=str(path))
                self.assertTrue((ast.get_docstring(tree) or '').strip(),
                                f"{path.name} has no module docstring")

    def test_the_c_sources_have_a_notice(self):
        sources = sorted((self._package() / '_c').glob('*.c'))
        if not sources:
            self.skipTest("the C sources are not installed")
        for path in sources:
            with self.subTest(file=path.name):
                header = '\n'.join(path.read_text().splitlines()[:25])
                self.assertIn(PHRASE, header)
                self.assertIn(REVIEWED, header)

    def test_the_repository_scripts_and_readmes_have_a_notice(self):
        root = self._repo()
        if root is None:
            self.skipTest("the repository layout is not present")
        for name in ('setup.py', 'README.md', 'docs/README.md',
                     'docs/generate_api.py', 'docs/euclib/euclib_viz.py'):
            path = root / name
            if not path.exists():
                continue
            with self.subTest(file=name):
                header = '\n'.join(path.read_text().splitlines()[:30])
                self.assertIn(PHRASE, header)
                self.assertIn(REVIEWED, header)

    def test_every_documentation_page_warns(self):
        root = self._repo()
        if root is None:
            self.skipTest("the docs checkout is not present")
        pages = [p for p in (root / 'docs' / 'euclib').rglob('*.md')
                 if '_build' not in p.parts]
        pages.append(root / 'docs' / 'README.md')
        scanned = 0
        for path in pages:
            if path.name in EXEMPT_PAGES:
                continue
            scanned += 1
            with self.subTest(page=str(path.relative_to(root))):
                header = '\n'.join(path.read_text().splitlines()[:50])
                self.assertIn(PHRASE, header)
                self.assertIn(REVIEWED, header)
        self.assertGreater(scanned, 60, "the walk is not looking where it should")

    def test_the_generated_api_index_warns(self):
        root = self._repo()
        if root is None:
            self.skipTest("the docs checkout is not present")
        index = root / 'docs' / 'euclib' / 'api.md'
        if not index.exists():
            self.skipTest("the API index has not been generated")
        header = '\n'.join(index.read_text().splitlines()[:40])
        self.assertIn(PHRASE, header)
        self.assertIn(REVIEWED, header)
