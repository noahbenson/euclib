#!/usr/bin/env python3
# AI ASSISTANCE NOTICE
# This file was written using an LLM and has not yet been carefully reviewed by a human.
"""Check an apologia's source-line coverage and quote accuracy.

The checker is deliberately read-only: it never executes project code, never
writes files, and never accesses the network. It inventories first-party
source/test/script/config files, parses the apologia notebooks, and verifies
that every non-empty included line is covered by an exact quote.

Marker and fence convention:

    <!-- apologia: file=src/foo.py lines=12-14 -->
    ```python
    <exact source lines 12-14>
    ```

See the skill's reference/coverage.md for the full grammar and defaults.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

INCLUDE_EXTS = {
    ".py",
    ".pyi",
    ".pyx",
    ".pxd",
    ".c",
    ".h",
    ".cc",
    ".cpp",
    ".cxx",
    ".hpp",
    ".hh",
    ".cu",
    ".cuh",
    ".f",
    ".f77",
    ".f90",
    ".f95",
    ".f03",
    ".for",
    ".jl",
    ".r",
    ".m",
    ".sh",
    ".bash",
    ".zsh",
    ".fish",
    ".ps1",
    ".bat",
    ".cmd",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".ts",
    ".tsx",
    ".css",
    ".scss",
    ".sass",
    ".less",
    ".html",
    ".htm",
    ".sql",
    ".lua",
    ".pl",
    ".pm",
    ".rb",
    ".go",
    ".rs",
    ".java",
    ".kt",
    ".scala",
    ".toml",
    ".yaml",
    ".yml",
    ".json",
    ".json5",
    ".ini",
    ".cfg",
    ".conf",
    ".properties",
    ".xml",
}

# Extensions that are documentation/data rather than code/config.
EXCLUDED_DOC_EXTS = {".md", ".rst", ".tex", ".bib", ".ipynb", ".txt"}

INCLUDE_NAMES = [
    "Dockerfile*",
    "Containerfile*",
    "Makefile",
    "GNUmakefile",
    "Justfile",
    "justfile",
    "CMakeLists.txt",
    "MANIFEST.in",
    "requirements*.txt",
    "environment*.yml",
    "environment*.yaml",
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "tox.ini",
    ".gitignore",
    ".gitattributes",
    ".dockerignore",
    ".editorconfig",
    ".pre-commit-config.yaml",
    ".env.example",
    ".env.sample",
    ".env.template",
    "CITATION.cff",
]

PRUNE_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".ipynb_checkpoints",
    "node_modules",
    "bower_components",
    ".venv",
    "venv",
    "env",
    ".tox",
    ".nox",
    ".eggs",
    "dist",
    "build",
    "out",
    "target",
    "_build",
    "site-packages",
    "vendor",
    "third_party",
    "third-party",
    "external",
    "deps",
    "generated",
    "gen",
    "htmlcov",
    ".hypothesis",
    ".cache",
}

EXCLUDE_GLOBS = [
    "*.lock",
    "*lock.json",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "Cargo.lock",
    "poetry.lock",
    "uv.lock",
    "pdm.lock",
    "Pipfile.lock",
    "composer.lock",
    "Gemfile.lock",
    "*.min.js",
    "*.min.css",
    "*.map",
    "*.pb.go",
    "*_pb2.py",
    "*_pb2_grpc.py",
    "*_generated.*",
    "*.zip",
    "*.tar",
    "*.tar.gz",
    "*.tgz",
    "*.gz",
    "*.bz2",
    "*.xz",
    "*.7z",
    "*.png",
    "*.jpg",
    "*.jpeg",
    "*.gif",
    "*.webp",
    "*.ico",
    "*.pdf",
    "*.svg",
    "*.npy",
    "*.npz",
    "*.nc",
    "*.nc4",
    "*.h5",
    "*.hdf5",
    "*.parquet",
    "*.feather",
    "*.pkl",
    "*.pickle",
    "*.nii",
    "*.nii.gz",
    "*.mat",
    "*.fits",
    "*.csv",
    "*.tsv",
    "*.dat",
    "*.bin",
    "*.db",
    "*.sqlite",
    "*.sqlite3",
    "*.pt",
    "*.pth",
    "*.ckpt",
    "*.onnx",
    "*.safetensors",
    "*.woff",
    "*.woff2",
    "*.ttf",
    "*.otf",
    "*.eot",
    "*.pyc",
    "*.pyo",
    "*.o",
    "*.a",
    "*.so",
    "*.dylib",
    "*.dll",
    "*.exe",
    "*.mod",
    "*.smod",
    ".coverage",
    "coverage.xml",
    ".env",
    ".env.*",
    "LICENSE",
    "LICENSE.*",
    "COPYING",
    "COPYING.*",
    "NOTICE",
    "AUTHORS",
    "CONTRIBUTORS",
]

SECRET_GLOBS = [
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "id_rsa*",
    "id_ed25519*",
    ".netrc",
    ".npmrc",
    ".pypirc",
    "*credentials*.json",
    "*credentials*.yaml",
    "*credentials*.yml",
    "*credentials*.toml",
    "*secrets*.json",
    "*secrets*.yaml",
    "*secrets*.yml",
    "*secrets*.toml",
]

MARKER_RE = re.compile(
    r"^[ \t]*<!--\s*apologia:\s*file=(?P<file>\S+)\s+"
    r"lines=(?P<start>[1-9][0-9]*)(?:-(?P<end>[1-9][0-9]*))?\s*-->[ \t]*$"
)
MARKER_PREFIX_RE = re.compile(r"^[ \t]*<!--\s*apologia\b", re.MULTILINE)
FENCE_OPEN_RE = re.compile(r"^(`{3,}|~{3,})(.*)$")
NOTEBOOK_NAME_RE = re.compile(
    r"^(?P<prefix>[0-9]{2}(?:\.[0-9]{2})*)-(?P<slug>[a-z0-9]+(?:-[a-z0-9]+)*)\.ipynb$"
)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass
class SourceFile:
    rel: str
    path: Path
    lines: list[str]
    nonempty: set[int]
    covered: set[int] = field(default_factory=set)
    is_test: bool = False
    moved_quotes: int = 0


@dataclass
class QuoteResult:
    notebook: str
    cell: int
    marker_line: int
    file: str
    start: int
    end: int
    status: str
    content: list[str] = field(default_factory=list)
    message: str = ""


@dataclass
class Report:
    project: Path
    apologia: Path
    files: dict[str, SourceFile] = field(default_factory=dict)
    excluded: list[tuple[str, str]] = field(default_factory=list)
    quotes: list[QuoteResult] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notebook_count: int = 0

    def error(self, message: str) -> None:
        self.errors.append(message)

    def warn(self, message: str) -> None:
        self.warnings.append(message)


# ---------------------------------------------------------------------------
# Inventory
# ---------------------------------------------------------------------------


def is_test_path(rel: str) -> bool:
    parts = PurePosixPath(rel).parts
    name = parts[-1] if parts else rel
    return (
        "tests" in parts
        or "test" in parts
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
    )


def normalize_ext(value: str) -> str:
    value = value.strip().lower()
    if not value:
        return value
    return value if value.startswith(".") else "." + value


def file_inventory_reason(
    rel: str,
    *,
    include_exts: set[str],
    include_globs: list[str],
    exclude_globs: list[str],
) -> tuple[bool, str]:
    """Return (included, reason) for a file path relative to project."""
    path = PurePosixPath(rel)
    name = path.name
    ext = path.suffix.lower()

    # Documentation and notebook files are out of scope unless explicitly
    # allowlisted by name (for example requirements*.txt).
    name_allow = any(fnmatch.fnmatchcase(name, pat) for pat in INCLUDE_NAMES)
    example_name = name in {".env.example", ".env.sample", ".env.template"}

    # Secret-bearing files are never in scope, even with --include. Environment
    # example files match the secret patterns but contain placeholders only.
    if not example_name and any(
        fnmatch.fnmatchcase(name, pat) for pat in SECRET_GLOBS
    ):
        return False, "secret-bearing filename"

    # An explicit user include re-includes a path after the default rules.
    if any(fnmatch.fnmatchcase(rel, pat) for pat in include_globs):
        return True, "user include"

    if any(fnmatch.fnmatchcase(rel, pat) for pat in exclude_globs):
        return False, "excluded by pattern"

    if example_name:
        return True, "environment example"

    if ext in EXCLUDED_DOC_EXTS and ext not in include_exts and not name_allow:
        return False, f"documentation extension {ext}"
    if any(fnmatch.fnmatchcase(rel, pat) for pat in EXCLUDE_GLOBS):
        return False, "default exclusion"
    if ext not in include_exts and not name_allow:
        return False, f"extension {ext or '(none)'} not in scope"
    return True, "first-party code/config"


def read_source(path: Path, max_bytes: int) -> tuple[list[str] | None, str]:
    try:
        size = path.stat().st_size
    except OSError as exc:
        return None, f"cannot stat: {exc}"
    if size > max_bytes:
        return None, f"larger than max-file-bytes ({size} > {max_bytes})"
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return None, f"cannot read: {exc}"
    if b"\x00" in raw:
        return None, "binary file (contains NUL)"
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return None, "not valid UTF-8"
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text.split("\n"), ""


def inventory_project(
    report: Report,
    project: Path,
    apologia: Path,
    *,
    include_exts: set[str],
    include_globs: list[str],
    exclude_globs: list[str],
    include_dir: set[str],
    max_file_bytes: int,
) -> None:
    apologia_resolved = apologia.resolve()
    for root, dirs, files in os.walk(project, followlinks=False):
        root_path = Path(root)
        rel_root = root_path.relative_to(project)
        rel_root_posix = rel_root.as_posix()
        if rel_root_posix == ".":
            rel_root_posix = ""

        kept_dirs = []
        for dirname in dirs:
            rel_dir = (
                f"{rel_root_posix}/{dirname}" if rel_root_posix else dirname
            )
            if dirname in include_dir:
                kept_dirs.append(dirname)
                continue
            if dirname in PRUNE_DIRS:
                report.excluded.append((rel_dir, "pruned directory"))
                continue
            kept_dirs.append(dirname)
        dirs[:] = kept_dirs

        for filename in sorted(files):
            rel = f"{rel_root_posix}/{filename}" if rel_root_posix else filename
            rel_posix = PurePosixPath(rel).as_posix()
            path = root_path / filename
            if path.is_symlink():
                report.excluded.append((rel_posix, "symlink"))
                continue
            try:
                if path.resolve() == apologia_resolved:
                    report.excluded.append((rel_posix, "apologia"))
                    continue
                if apologia_resolved in path.resolve().parents:
                    report.excluded.append((rel_posix, "apologia"))
                    continue
            except OSError:
                pass
            included, reason = file_inventory_reason(
                rel_posix,
                include_exts=include_exts,
                include_globs=include_globs,
                exclude_globs=exclude_globs,
            )
            if not included:
                report.excluded.append((rel_posix, reason))
                continue
            lines, read_reason = read_source(path, max_file_bytes)
            if lines is None:
                report.excluded.append((rel_posix, read_reason))
                if read_reason.startswith("larger than"):
                    report.warn(f"{rel_posix}: {read_reason}")
                continue
            nonempty = {i + 1 for i, line in enumerate(lines) if line.strip()}
            report.files[rel_posix] = SourceFile(
                rel=rel_posix,
                path=path,
                lines=lines,
                nonempty=nonempty,
                is_test=is_test_path(rel_posix),
            )


# ---------------------------------------------------------------------------
# Notebook parsing
# ---------------------------------------------------------------------------


def cell_text(cell: dict) -> str:
    source = cell.get("source", "")
    if isinstance(source, str):
        return source
    if isinstance(source, list):
        parts = [str(part) for part in source]
        if parts and all(part.endswith("\n") for part in parts[:-1]):
            return "".join(parts)
        return "\n".join(parts)
    return str(source)


def is_fence_open(line: str) -> re.Match | None:
    if not line or line[0] not in "`~":
        return None
    return FENCE_OPEN_RE.match(line)


def is_fence_close(line: str, char: str, length: int) -> bool:
    stripped = line.rstrip()
    return (
        bool(stripped)
        and len(stripped) >= length
        and set(stripped) == {char}
    )


def parse_markdown_cell(
    text: str,
    notebook_rel: str,
    cell_index: int,
    report: Report,
) -> None:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]

        # Ignore unmarked fenced blocks so marker-looking text inside them is
        # not treated as an apologia marker.
        fence = is_fence_open(line)
        if fence:
            char = fence.group(1)[0]
            length = len(fence.group(1))
            i += 1
            while i < len(lines) and not is_fence_close(lines[i], char, length):
                i += 1
            i += 1
            continue

        marker = MARKER_RE.match(line)
        if marker:
            file_rel = marker.group("file")
            start = int(marker.group("start"))
            end = int(marker.group("end") or start)
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j >= len(lines):
                report.error(
                    f"{notebook_rel} cell {cell_index}: marker at line {i + 1} "
                    "is not followed by a fenced code block"
                )
                i += 1
                continue
            open_fence = is_fence_open(lines[j])
            if not open_fence:
                report.error(
                    f"{notebook_rel} cell {cell_index}: marker at line {i + 1} "
                    "is not followed by a fence"
                )
                i += 1
                continue
            char = open_fence.group(1)[0]
            length = len(open_fence.group(1))
            content: list[str] = []
            j += 1
            while j < len(lines) and not is_fence_close(lines[j], char, length):
                content.append(lines[j])
                j += 1
            if j >= len(lines):
                report.error(
                    f"{notebook_rel} cell {cell_index}: unterminated fence after "
                    f"marker at line {i + 1}"
                )
                i += 1
                continue
            if not content:
                report.error(
                    f"{notebook_rel} cell {cell_index}: empty quote for "
                    f"{file_rel}:{start}-{end}"
                )
                i = j + 1
                continue
            report.quotes.append(
                QuoteResult(
                    notebook=notebook_rel,
                    cell=cell_index,
                    marker_line=i + 1,
                    file=file_rel,
                    start=start,
                    end=end,
                    status="pending",
                    content=content,
                )
            )
            i = j + 1
            continue

        if MARKER_PREFIX_RE.match(line):
            report.error(
                f"{notebook_rel} cell {cell_index}: malformed apologia marker "
                f"at line {i + 1}"
            )
        i += 1


def parse_notebooks(apologia: Path, report: Report) -> None:
    notebooks = sorted(
        p
        for p in apologia.rglob("*.ipynb")
        if ".ipynb_checkpoints" not in p.parts
    )
    report.notebook_count = len(notebooks)
    rels = {p.relative_to(apologia).as_posix() for p in notebooks}

    for required in ("00-index.ipynb", "01-overview.ipynb", "99-references.ipynb"):
        if required not in rels:
            report.warn(f"missing required notebook: {required}")

    # Validate naming and sibling prefixes.
    seen_prefixes: dict[str, dict[str, str]] = {}
    for p in notebooks:
        rel = p.relative_to(apologia).as_posix()
        name = p.name
        if rel in {"00-index.ipynb", "01-overview.ipynb", "99-references.ipynb"}:
            continue
        if rel.startswith("90-demos/"):
            if not re.match(
                r"^90-demos/90\.\d{2}-[a-z0-9]+(?:-[a-z0-9]+)*\.ipynb$", rel
            ):
                report.warn(f"unexpected demo notebook name: {rel}")
            continue
        m = NOTEBOOK_NAME_RE.match(name)
        if not m:
            report.warn(f"unexpected notebook name: {rel}")
            continue
        prefix = m.group("prefix")
        parent = PurePosixPath(rel).parent.as_posix()
        seen_prefixes.setdefault(parent, {})
        if prefix in seen_prefixes[parent]:
            report.warn(
                f"duplicate notebook prefix {prefix} in {parent or '.'}: "
                f"{seen_prefixes[parent][prefix]} and {rel}"
            )
        else:
            seen_prefixes[parent][prefix] = rel

    # Encourage a same-stem introduction for each narrative directory.
    for directory in sorted(
        {PurePosixPath(r).parent.as_posix() for r in rels} - {"."}
    ):
        if directory.startswith("90-demos"):
            continue
        d = PurePosixPath(directory)
        intro = f"{d.as_posix()}.ipynb"
        if intro not in rels:
            report.warn(f"directory {directory}/ has no same-stem introduction notebook")

    for p in notebooks:
        rel = p.relative_to(apologia).as_posix()
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            report.error(f"{rel}: invalid notebook JSON: {exc}")
            continue
        cells = data.get("cells", [])
        if not isinstance(cells, list):
            report.error(f"{rel}: notebook has no cell list")
            continue
        for index, cell in enumerate(cells):
            if not isinstance(cell, dict):
                continue
            text = cell_text(cell)
            if cell.get("cell_type") == "markdown":
                parse_markdown_cell(text, rel, index, report)
            elif MARKER_PREFIX_RE.search(text):
                report.warn(
                    f"{rel} cell {index}: apologia marker in a "
                    f"{cell.get('cell_type', 'non-markdown')} cell"
                )


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def normalize_line(line: str, trailing: str) -> str:
    if trailing == "exact":
        return line
    return line.rstrip(" \t")


def find_block(source: list[str], block: list[str]) -> list[int]:
    n = len(block)
    if n == 0 or n > len(source):
        return []
    return [
        i
        for i in range(len(source) - n + 1)
        if source[i : i + n] == block
    ]


def verify_quotes(report: Report, *, trailing: str) -> None:
    for quote in report.quotes:
        content = quote.content
        path = PurePosixPath(quote.file)
        if path.is_absolute() or ".." in path.parts:
            report.error(
                f"{quote.notebook} cell {quote.cell}: marker file must be a "
                f"relative path inside the project: {quote.file}"
            )
            quote.status = "error"
            continue
        rel = path.as_posix()
        source_file = report.files.get(rel)
        if source_file is None:
            excluded = next((r for f, r in report.excluded if f == rel), None)
            if excluded:
                report.warn(
                    f"{quote.notebook} cell {quote.cell}: marker target {rel} "
                    f"is excluded ({excluded})"
                )
                quote.status = "warning"
            else:
                report.error(
                    f"{quote.notebook} cell {quote.cell}: missing source file "
                    f"{rel}"
                )
                quote.status = "error"
            continue
        if quote.start < 1 or quote.end < quote.start:
            report.error(
                f"{quote.notebook} cell {quote.cell}: invalid line range "
                f"{quote.start}-{quote.end} for {rel}"
            )
            quote.status = "error"
            continue
        if quote.end > len(source_file.lines):
            report.error(
                f"{quote.notebook} cell {quote.cell}: line range "
                f"{quote.start}-{quote.end} exceeds {rel} "
                f"({len(source_file.lines)} lines)"
            )
            quote.status = "error"
            continue

        quoted = [normalize_line(line, trailing) for line in content]
        source = [normalize_line(line, trailing) for line in source_file.lines]
        claimed = source[quote.start - 1 : quote.end]
        if claimed == quoted:
            for line_no in range(quote.start, quote.end + 1):
                source_file.covered.add(line_no)
            quote.status = "ok"
            continue

        matches = find_block(source, quoted)
        if len(matches) == 1:
            found = matches[0] + 1
            quote.status = "moved"
            quote.message = f"quoted block found at {rel}:{found}"
            source_file.moved_quotes += 1
            report.warn(
                f"{quote.notebook} cell {quote.cell}: quote for {rel} "
                f"lines={quote.start}-{quote.end} moved to lines="
                f"{found}-{found + len(quoted) - 1}"
            )
            for line_no in range(found, found + len(quoted)):
                source_file.covered.add(line_no)
            continue

        if len(matches) > 1:
            report.error(
                f"{quote.notebook} cell {quote.cell}: quote for {rel} occurs "
                f"at multiple locations; make the line range unambiguous"
            )
            quote.status = "error"
            continue

        report.error(
            f"{quote.notebook} cell {quote.cell}: quote does not match "
            f"{rel} lines {quote.start}-{quote.end}"
        )
        quote.status = "error"


def collect_uncovered(report: Report) -> list[tuple[str, int, str]]:
    out: list[tuple[str, int, str]] = []
    for rel, source_file in sorted(report.files.items()):
        for line_no in sorted(source_file.nonempty - source_file.covered):
            out.append((rel, line_no, source_file.lines[line_no - 1]))
    return out


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def build_data(report: Report, uncovered: list[tuple[str, int, str]]) -> dict:
    files = []
    for rel, source_file in sorted(report.files.items()):
        total = len(source_file.nonempty)
        covered = len(source_file.nonempty & source_file.covered)
        files.append(
            {
                "path": rel,
                "test": source_file.is_test,
                "nonempty": total,
                "covered": covered,
                "uncovered": total - covered,
                "moved_quotes": source_file.moved_quotes,
            }
        )
    quote_data = []
    for quote in report.quotes:
        quote_data.append(
            {
                "notebook": quote.notebook,
                "cell": quote.cell,
                "marker_line": quote.marker_line,
                "file": quote.file,
                "lines": [quote.start, quote.end],
                "status": quote.status,
                "message": quote.message,
            }
        )
    total_nonempty = sum(len(f.nonempty) for f in report.files.values())
    total_covered = sum(len(f.nonempty & f.covered) for f in report.files.values())
    return {
        "project": str(report.project),
        "apologia": str(report.apologia),
        "summary": {
            "files_included": len(report.files),
            "files_excluded": len(report.excluded),
            "notebooks": report.notebook_count,
            "nonempty_lines": total_nonempty,
            "covered_lines": total_covered,
            "uncovered_lines": len(uncovered),
            "quotes": len(report.quotes),
            "errors": len(report.errors),
            "warnings": len(report.warnings),
            "coverage": (
                1.0 if total_nonempty == 0 else total_covered / total_nonempty
            ),
        },
        "files": files,
        "excluded": [
            {"path": rel, "reason": reason}
            for rel, reason in sorted(report.excluded)
        ],
        "quotes": quote_data,
        "uncovered": [
            {"file": rel, "line": line_no, "text": text}
            for rel, line_no, text in uncovered
        ],
        "errors": report.errors,
        "warnings": report.warnings,
    }


def print_text(
    report: Report,
    uncovered: list[tuple[str, int, str]],
    *,
    strict: bool,
    quiet: bool,
) -> None:
    if not quiet:
        for rel, line_no, text in uncovered:
            print(f"UNCOVERED {rel}:{line_no}: {text.strip()}")
        for error in report.errors:
            print(f"ERROR {error}")
        for warning in report.warnings:
            print(f"WARNING {warning}")
    elif uncovered or report.errors:
        for rel, line_no, text in uncovered:
            print(f"UNCOVERED {rel}:{line_no}: {text.strip()}")
        for error in report.errors:
            print(f"ERROR {error}")

    total = sum(len(f.nonempty) for f in report.files.values())
    covered = sum(len(f.nonempty & f.covered) for f in report.files.values())
    tests = [f for f in report.files.values() if f.is_test]
    test_total = sum(len(f.nonempty) for f in tests)
    test_covered = sum(len(f.nonempty & f.covered) for f in tests)
    print()
    print(
        f"SUMMARY files={len(report.files)} excluded={len(report.excluded)} "
        f"notebooks={report.notebook_count} lines={total} covered={covered} "
        f"uncovered={len(uncovered)} quotes={len(report.quotes)} "
        f"errors={len(report.errors)} warnings={len(report.warnings)}"
    )
    if tests:
        print(f"TESTS lines={test_total} covered={test_covered}")
    failed = bool(uncovered or report.errors or (strict and report.warnings))
    print("FAIL" if failed else "OK")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Check an apologia's line coverage and exact code quotes. "
            "Read-only; does not execute project code."
        )
    )
    parser.add_argument("--project", required=True, help="project repository root")
    parser.add_argument(
        "--apologia",
        default=None,
        help="apologia root; default: <project-parent>/apologia/<project-name>",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="additional path glob to exclude (repeatable)",
    )
    parser.add_argument(
        "--include",
        action="append",
        default=[],
        help="path glob to re-include after exclusions (repeatable)",
    )
    parser.add_argument(
        "--include-ext",
        action="append",
        default=[],
        help="additional file extension, e.g. .zig (repeatable or comma-separated)",
    )
    parser.add_argument(
        "--include-dir",
        action="append",
        default=[],
        help="directory name to un-prune (repeatable)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="treat warnings (moved quotes, structure issues) as failures",
    )
    parser.add_argument(
        "--trailing-whitespace",
        choices=("ignore", "exact"),
        default="ignore",
        help="compare trailing whitespace exactly or ignore it (default: ignore)",
    )
    parser.add_argument(
        "--max-file-bytes",
        type=int,
        default=1024 * 1024,
        help="skip larger files and warn (default: 1048576)",
    )
    parser.add_argument(
        "--inventory",
        action="store_true",
        help="list included and excluded files with reasons; do not check coverage",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit machine-readable JSON",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="print only failures and the summary",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    project = Path(args.project).expanduser().resolve()
    if not project.is_dir():
        print(f"ERROR: project directory not found: {project}", file=sys.stderr)
        return 2

    if args.apologia:
        apologia = Path(args.apologia).expanduser().resolve()
    else:
        apologia = (project.parent / "apologia" / project.name).resolve()
    if not apologia.is_dir():
        print(f"ERROR: apologia directory not found: {apologia}", file=sys.stderr)
        return 2

    include_exts = set(INCLUDE_EXTS)
    for value in args.include_ext:
        for part in value.split(","):
            ext = normalize_ext(part)
            if ext:
                include_exts.add(ext)
    include_globs = list(args.include)
    exclude_globs = list(args.exclude)
    include_dir = set(args.include_dir)

    report = Report(project=project, apologia=apologia)
    inventory_project(
        report,
        project,
        apologia,
        include_exts=include_exts,
        include_globs=include_globs,
        exclude_globs=exclude_globs,
        include_dir=include_dir,
        max_file_bytes=args.max_file_bytes,
    )

    if args.inventory:
        data = build_data(report, [])
        data["inventory"] = {
            "included": sorted(report.files),
            "excluded": [
                {"path": rel, "reason": reason}
                for rel, reason in sorted(report.excluded)
            ],
        }
        if args.json:
            print(json.dumps(data, indent=2, sort_keys=True))
        else:
            for rel in sorted(report.files):
                print(f"INCLUDE {rel}")
            for rel, reason in sorted(report.excluded):
                print(f"EXCLUDE {rel} ({reason})")
            print(
                f"\nSUMMARY included={len(report.files)} "
                f"excluded={len(report.excluded)}"
            )
        return 0

    parse_notebooks(apologia, report)
    verify_quotes(report, trailing=args.trailing_whitespace)
    uncovered = collect_uncovered(report)
    data = build_data(report, uncovered)

    if args.json:
        print(json.dumps(data, indent=2, sort_keys=True))
    else:
        print_text(
            report,
            uncovered,
            strict=args.strict,
            quiet=args.quiet,
        )

    failed = bool(uncovered or report.errors or (args.strict and report.warnings))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
