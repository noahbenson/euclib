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
docstring. A file's notice is either unreviewed, which says so, or reviewed,
which is marked ``[REVIEWED]`` and states who reviewed the file and when. The
check is deliberately on the *header region* of each file: a notice mentioned
in the body --- in this test's own assertion, for example --- does not count.
'''

# Dependencies ###############################################################

from __future__ import annotations

import ast
import pathlib
import re
from unittest import TestCase

import euclib


# Constants ##################################################################

#: The phrase every notice carries, whether or not the file has been reviewed.
#: The test checks the header region only, so this file's own assertions do not
#: count as a notice.
PHRASE = 'written with AI assistance'

#: The notice's opening words, with the two spellings the project uses for
#: source comments and prose. A reviewed notice carries ``[REVIEWED]`` on that
#: first line; an unreviewed one says that it has not been reviewed.
NOTICE = re.compile(r'AI[-\s]assistance\s+notice', re.IGNORECASE)
REVIEWED = '[REVIEWED]'
UNREVIEWED = 'has not yet been carefully reviewed by a human'

#: A reviewed notice names who reviewed the file and the date of the last
#: review. The name is not checked semantically: the test only requires that a
#: review verb precedes a "by" clause with a name after it, and that an ISO
#: date appears in the notice. Whether the stated reviewer and date are true is
#: a human matter.
REVIEWER = re.compile(r'\b(?:reviewed|checked|edited)\b[^\n]*\bby\s+\S',
                      re.IGNORECASE)
REVIEW_DATE = re.compile(r'\b\d{4}-\d{2}-\d{2}\b')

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

    @staticmethod
    def _notice(header, /):
        '''Returns the notice's first line and its text.

        The text runs from the first line to the first blank. An empty comment
        line or the end of a C comment ends the block, so a date or a name in
        the module description below the notice does not satisfy the
        reviewed-notice requirements. An admonition delimited by ``:::`` runs
        to its closing delimiter instead. The comment markers are removed and
        the lines joined, because the notice is wrapped and a phrase may span
        two lines.
        '''
        lines = header.splitlines()
        start = next((i for i, line in enumerate(lines) if NOTICE.search(line)),
                     None)
        if start is None:
            start = next((i for i, line in enumerate(lines) if PHRASE in line),
                         None)
        if start is None:
            return '', ''
        block = [lines[start]]
        if lines[start].strip().startswith(':::'):
            for line in lines[start + 1:]:
                if line.strip() == ':::':
                    break
                block.append(line)
        else:
            for line in lines[start + 1:]:
                if line.strip() in {'', '*', '*/', '#', '>'}:
                    break
                block.append(line)
        cleaned = []
        for line in block:
            stripped = line.strip()
            for prefix in ('#', '*', '>', '//'):
                while stripped.startswith(prefix):
                    stripped = stripped[1:].strip()
            cleaned.append(stripped)
        return block[0], ' '.join(cleaned)

    def _assert_notice(self, header, /):
        '''Asserts that a header carries an unreviewed or a reviewed notice.'''
        first, notice = self._notice(header)
        self.assertIn(PHRASE, notice)
        if REVIEWED in first:
            self.assertRegex(
                notice, REVIEWER,
                'a reviewed notice must say who reviewed the file')
            self.assertRegex(
                notice, REVIEW_DATE,
                'a reviewed notice must give the date of the last review')
        else:
            self.assertIn(UNREVIEWED, notice,
                          'an unreviewed notice must say it is unreviewed')

    def _python_files(self):
        for path in sorted(self._package().rglob('*.py')):
            if path.is_file() and '__pycache__' not in path.parts:
                yield path

    def test_every_python_file_has_a_notice(self):
        scanned = 0
        for path in self._python_files():
            scanned += 1
            with self.subTest(file=str(path.relative_to(self._package()))):
                header = '\n'.join(path.read_text(encoding='utf-8').splitlines()[:20])
                self._assert_notice(header)
        self.assertGreater(scanned, 80, "the walk is not looking where it should")

    def test_every_python_file_has_a_module_docstring(self):
        for path in self._python_files():
            with self.subTest(file=str(path.relative_to(self._package()))):
                tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
                self.assertTrue((ast.get_docstring(tree) or '').strip(),
                                f"{path.name} has no module docstring")

    def test_the_c_sources_have_a_notice(self):
        sources = sorted((self._package() / '_c').glob('*.c'))
        if not sources:
            self.skipTest("the C sources are not installed")
        for path in sources:
            with self.subTest(file=path.name):
                header = '\n'.join(path.read_text(encoding='utf-8').splitlines()[:25])
                self._assert_notice(header)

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
                header = '\n'.join(path.read_text(encoding='utf-8').splitlines()[:30])
                self._assert_notice(header)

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
                header = '\n'.join(path.read_text(encoding='utf-8').splitlines()[:50])
                self._assert_notice(header)
        self.assertGreater(scanned, 60, "the walk is not looking where it should")

    def test_the_generated_api_index_warns(self):
        root = self._repo()
        if root is None:
            self.skipTest("the docs checkout is not present")
        index = root / 'docs' / 'euclib' / 'api.md'
        if not index.exists():
            self.skipTest("the API index has not been generated")
        header = '\n'.join(index.read_text(encoding='utf-8').splitlines()[:40])
        self._assert_notice(header)
