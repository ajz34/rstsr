---
sidebar_label: 0007 - Doctest-verified API docs
sidebar_position: 7
rstsr_meta:
  date: 2026-09-06
  rstsr_version: "0.8.0"
  ai_generated: true
---

# ADR 0007 - Doctest-verified API documentation

## Context

rustdoc doctests have a structural blind spot: they compile and run the
example code but say nothing about the `// output:` comments shown next to
it - pasted output can rot silently while every doctest stays green.
rstsr-book's listings policy had already confronted this (`doc-guide.mdx`:
output "must be real, and must not be given based on guessing"), but the
`doc_draft` tests asserted only values (`rt::allclose`, shape/stride
`assert_eq!`), never the printed string - so displayed output was
trust-based. In AI-generated docs, invented-but-plausible output is the
default failure mode.

## Decision

API docstring examples in `rstsr-core` are verified **twice**:

1. They are real rustdoc doctests executed by `cargo test -p rstsr-core
   --doc` in CI.
2. Each originates from a `tests/doc_draft/` integration test that
   additionally asserts the *printed output string* matches what the
   docstring displays.

The invariant is one-directional: **doc_draft first, docstring second**;
displayed output lines come from the run unchanged; any edit goes through
the doc_draft run again. Policy details: skill `api-doc-conventions`
(`rstsr-agents/skills/api-doc-conventions/SKILL.md`) §5.

## Considered

- **Doctests only** (add `--doc` to CI, skip string assertions) - rejected:
  leaves the displayed-output rot hole open.
- **Extraction sync tests** (a test that parses docstrings and diffs code
  blocks against `doc_draft` anchors) - rejected: verifies the strongest
  property (docstring↔test identity) but is fragile machinery around
  rustdoc's parsing (hidden `#` lines, `compile_fail`/`text` fences) for
  marginal gain over the chosen scheme.
- **Convention only** (keep "paste real output" as an unenforced
  instruction) - rejected: it is what existed, and it did not survive
  contact with AI-generated docs, where invented-but-plausible output is
  the default failure mode.

## Consequences

- The accepted cost is deliberate duplication: an example that shows output
  exists in two places (docstring with hidden setup lines, `doc_draft` with
  assertions), and byte-identity between them is explicitly *not* required
  - the docstring may trim lines. The invariant that matters is the
  one-directional rule above.
- String assertions (`assert_eq!(format!("{result}"), ...)`) are mandatory
  in the twin exactly when the docstring displays that output; hidden
  in-docstring `# assert!` lines remain SHOULD (they verify values in-situ,
  cheaply).
- Future maintainers reading `doc_draft` should not "simplify away" the
  string assertions as redundant with the value asserts - they are the only
  guard on the *displayed text*, which is what users read.

## Amendment 2026-12-16: doc_draft-first verification for `rstsr-linalg-traits`

The same two-check example rule now governs the API documentation of
`rstsr-linalg-traits`: the authored Markdown included by the macro-generated
`rt::linalg` docs, including the documents that carry the generated
`# Device support` blocks. The rest of this record is unchanged.

- **Doc_draft first remains the direction of truth.** Examples in the linalg API
  Markdown originate from integration tests under
  `rstsr-linalg-traits/tests/doc_draft/`, which assert both values and, for any
  displayed output, the exact output string. Displayed output is copied from a
  real `--nocapture` run. Examples display deterministic quantities (typically
  eigenvalues); eigenvector claims are verified by shape, residual and
  orthogonality rather than sign-dependent printed values.
- **Doctests still run.** Examples in the included Markdown are real rustdoc
  doctests executed under the crate's linalg test configuration.
- **Run configuration.** Linalg `doc_draft` and doctest runs enable OpenBLAS and
  `faer`, set `RSTSR_DEV=1`, and pass `--test-threads=1` on every host:
  `RSTSR_DEV=1 cargo test -p rstsr-linalg-traits --test doc_draft --release --features faer -- --test-threads=1 --nocapture`
  and
  `RSTSR_DEV=1 cargo test -p rstsr-linalg-traits --doc --release --features faer -- --test-threads=1`.
- **Binding on touch.** Existing untouched linalg functions are not required to
  have `doc_draft` tests until a documentation campaign or another change
  touches them; the rule applies to new and changed linalg API docs. Policy
  details remain in skill `api-doc-conventions` §5.
