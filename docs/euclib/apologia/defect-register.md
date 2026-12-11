# euclib defect and inconsistency register

:::{admonition} Warning: This page was written with AI assistance.
:class: warning

This page was written with AI assistance and has not yet been carefully
reviewed by a human. It records open findings for the human reviewer; verify
each entry against the cited source and the apologia before relying on it.
:::

This file records the inconsistencies and limitations that remain unresolved in
the project at base revision `086df05` (2026-12-11). It is published as
Appendix A of the Code Apologia. Entries D001 and D002 were found at revision
`0888f24` (2026-12-06) and remain unresolved at the base revision. Entries are
numbered from D001 within this record.

Status values:

- **open** — found, not yet discussed.
- **wontfix** — agreed to leave as is; the apologia explains the text where it
  is in scope.

## Entries

### D001 — `ops/_geodesic.py` states a current limitation

- Location: `src/euclib/ops/_geodesic.py:23`.
- Observed: the docstring says mid-edge sources are left for a later release.
  This is a real, present limitation rather than stale text.
- Type: limitation statement (recorded here for completeness; not a defect).
- Status: wontfix (2026-12-06) — the text states a true present limitation,
  and the apologia explains it as such.

### D002 — out-of-scope docs cite `blob/main`

- Location: six links in three example pages under `docs/euclib/examples/`
  (outside this apologia's source coverage).
- Observed: they cite `blob/main` rather than a pinned commit, contrary to the
  documented provenance policy.
- Type: provenance drift.
- Status: open (2026-12-11) — the links remain. They are outside the
  apologia's source coverage, and changing them is outside this review pass;
  the entry remains here so the documentation pass has the finding.
