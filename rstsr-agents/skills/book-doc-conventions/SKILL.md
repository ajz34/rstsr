---
name: book-doc-conventions
description: RSTSR book (Docusaurus) editing and generation policy. Use when creating, editing, or translating a book page, writing or regenerating a capability table or device-support view, checking or setting page provenance/version metadata, or running docs-harness generation, freshness, test, translation, or release checks. Covers English-first zh-hans parity, self-describing tables, stable anchors, generated-file boundaries, and review gates.
---

# book-doc-conventions: RSTSR book editing and generation policy

Operational policy for the published RSTSR book (`book/`). The book is a view of
two sources: authored MDX and listings, and the checked-in capability ledger.
The rustdoc side is skill `api-doc-conventions`; the architecture is ADR-0019.
Mechanics live elsewhere and are not repeated here: page embedding, listings,
build commands and the metadata schema in `book/dev/doc-guide.mdx`; ledger
schema, validation and renderer contract in `book/docs-harness/README.md` and
`book/docs-harness/schema.json`.

## Workflow

1. **Choose the edit point.** An authored page under `book/docs/` or
   `book/dev/` is edited as English MDX. A capability fact, generated table,
   device-support page or machine record is edited in the ledger data or
   renderer/locale source under `book/docs-harness/` and regenerated - never by
   editing generated output.
2. **Author English first.** Apply §§1-5. For a capability change, update the
   ledger record and its evidence in the same change as the affected code/test.
3. **Mirror zh-hans in the same change.** Add or update the mapped translation;
   localize labels over shared facts (§1).
4. **Generate and check.** From `book/`: `npm run docs:generate` when generated
   output changes, then `npm run docs:check`, `npm run docs:test`, and
   `npm run docs:translations -- --base <git-base>`. Run the build/listing
   checks in `book/dev/doc-guide.mdx` when listings or page structure change.
5. **Review and hand off.** Obtain independent semantic review of factual
   claims against ledger/source/tests and independent translation parity review;
   record `reviewed` truthfully (`partial` until review and maintainer
   acceptance are complete). Stop for maintainer acceptance; do not claim
   post-publication release checks before `npm run docs:release` has run after
   publication.

Completion criterion: English and mapped zh-hans changed together; metadata
truthful; generated output fresh (`docs:check`); harness tests and translation
check pass; the Docusaurus build and listings checks pass without warnings; and
`reviewed` reflects the actual review state.

## 1. English first, zh-hans in the same change

English is canonical. Every new or changed published English page under
`book/docs/` or `book/dev/` must have its mapped zh-hans counterpart created or
updated in the same change. Untouched legacy pages that never had a translation
are not retroactively required; touching a page triggers its counterpart.

| English source | Mapped zh-hans page |
| --- | --- |
| `book/docs/<path>.mdx` | `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/<path>.mdx` |
| `book/dev/<path>.mdx` | `book/i18n/zh-hans/docusaurus-plugin-content-docs-dev/current/<path>.mdx` |
| `book/dev/adr/<adr>.mdx` (symlink to `rstsr-agents/adr/`) | `book/i18n/zh-hans/docusaurus-plugin-content-docs-dev/current/adr/<adr>.mdx` |

- Translate from the stable English source, after the English content. The
  Chinese wording need not be fully polished, but it must be in parity and must
  not lag; English technical terms and parenthetical clarifications are allowed.
- **Generated tables and pages** are emitted in both locales from the same
  ledger. Localize labels, column headers, captions and legends; keep facts,
  status and verification tokens, numbers, row keys, explicit anchors and links
  identical between locales. A translation never becomes an independent source
  of facts, and generated output in one locale is never hand-edited.
- An ADR amendment is translated as a corresponding section appended to the
  existing zh-hans translation; preserve the original translation untouched.
- `npm run docs:translations -- --base <git-base>` checks that every changed
  English docs/dev page has a changed or added mapped zh-hans page in the diff.
  It does not grade translation quality; semantic translation review remains a
  review gate (§7).

## 2. Metadata, version, and provenance

`rstsr_meta` fields must be truthful; see `book/dev/doc-guide.mdx` for the
schema.

- `date` (YYYY-MM-DD) records when the page content changed or was reviewed.
  It is separate from the documented version and from review state.
- `rstsr_version` is the exact documented source baseline. Read it from the
  workspace version in root `Cargo.toml`; prerelease versions are valid (for
  example `"0.11.0-alpha.1"`). It is not a publication date or a review date.
  Generated book pages take the workspace version and curated snapshot date; do
  not hand-maintain stale values. Rustdoc API/facade summaries omit snapshot
  and reviewed metadata; docs.rs supplies version context, while curated
  provenance stays on book detail pages and in `capabilities.json` and manual
  evidence. Historical ADR metadata is not rewritten.
- `ai_generated`: `true` (AI-drafted), `false` (human-written), `partial`
  (mixed human/AI or AI-edited), `translated` (translated from a source, named
  in `translated`). An AI-edited page must not remain `false`.
- `translated`: on translated pages, the source language (`en` for zh-hans
  pages). Omit it on canonical English pages.
- `reviewed`: `true` only after the review is complete; `false` when not
  reviewed; `partial` while review or final maintainer acceptance is pending.
  New AI-authored or AI-edited pages normally carry `reviewed: partial` until
  independent review and maintainer acceptance finish; an author never marks
  their own unreviewed page `reviewed: true`.
- AI drafting and editing of book prose are allowed when provenance is truthful,
  factual claims receive independent semantic review, and the maintainer
  accepts the result. There is no blanket prohibition on direct AI prose; there
  is also no self-certification.
- New or changed pages use current values in the expected shape (the example
  below shows the baseline at adoption; take the date and version from the
  current page and root `Cargo.toml`):

  ```yaml
  # canonical English page
  rstsr_meta:
    date: 2026-12-16
    rstsr_version: "0.11.0-alpha.1"
    ai_generated: partial
    reviewed: partial

  # mapped zh-hans translation
  rstsr_meta:
    date: 2026-12-16
    rstsr_version: "0.11.0-alpha.1"
    ai_generated: translated
    translated: en
    reviewed: partial
  ```

- Links to API docs use the exact workspace version, never `/latest`. If that
  version is not published for a crate, label it unavailable or unreleased
  rather than silently linking another version. The release gate re-checks
  version labels, docs.rs targets and targeted API content.

## 3. Generated files and the capability ledger

The checked-in capability ledger is the source of truth for device support. Its
data lives under `book/docs-harness/data/`; its schema, validators, renderers
and tests live under `book/docs-harness/`. One record covers one semantic API
form × concrete device type; implementation status, route, verification,
conditions, lifecycle and evidence are separate fields. Trait impls and tests
seed the ledger; they do not replace it.

- **Public vocabulary**. Five device classes: Serial, Faer, CPU BLAS, CUDA,
  HIP. The factual unit stays the concrete backend: CPU BLAS is one class and
  one normal table row, with concrete backends underneath and backend-specific
  differences exposed where they apply. Closed status tokens: `implemented`,
  `conditional`, `not implemented`, `not applicable`. Closed verification tokens:
  `runtime-CI`, `runtime-manual`, `host-CI-only`, `compile-only`,
  `not verified`. Do not use `partial` as a status, unqualified "supported",
  or "not tested"; transfer endpoints are `not applicable` for compute
  operations, not `not implemented`; aliases are not rows. Never infer absence
  from the docs.rs feature set.
- **Generated outputs** (current paths; schema field names may evolve):
  `# Device support` marked generated regions in the linalg API Markdown under
  `rstsr-linalg-traits/src/docs/`; the feature-independent facade page
  `rstsr/src/docs/device_support.md`; bilingual device-first pages under
  `book/docs/reference/device-support/` (index, per-device pages, CPU BLAS
  detail) with mapped zh-hans pages; and the machine JSON at
  `book/static/data/capabilities.json`.
- **Editing boundary**. Never hand-edit generated pages, generated regions in
  authored Markdown, or the capability JSON. Change the ledger data or the
  generator/locale source and run `npm run docs:generate`; generation is offline
  and deterministic, and a second run must produce identical output. Snapshot
  version, commit and date are curated inputs, never wall-clock time or ambient
  `HEAD`. `npm run docs:check` fails when checked-in output is stale or the
  ledger violates its schema/evidence rules.
- **Book presentation**. Per-device pages are primary; the function × device
  index is a small secondary table; the CPU BLAS detail carries per-backend
  facts. Do not publish a very wide matrix or a device × order matrix. State
  each view's scope and completeness; an API outside the recorded ledger scope
  is not implied unsupported. Backend/form exceptions (for example KML's
  2-D-only `eigvalsh`, Faer's missing generalized `eigvalsh`) are stated
  explicitly in summary notes and detailed on the affected pages, never
  flattened into a class status.
- **Markdown-first generated MDX**. Generated book pages are plain Markdown
  wherever Markdown expresses the fact: standard Markdown tables with a
  plain-text caption/scope paragraph, concise cells, and token legends/notes
  below the table; explicit heading anchors (`## Title {#stable-id}`); Markdown
  bullets and Docusaurus admonitions; and normal relative Markdown links
  between generated pages. Do not emit HTML table trees, JSX components,
  `useBaseUrl`, `className`, `style`, or `data-*` attributes in generated MDX;
  use HTML/JSX only when a requirement cannot be expressed in Markdown, and
  justify it in review. For the static capability JSON use the Docusaurus
  Markdown link `pathname:///data/capabilities.json` (the build resolves it
  under the active locale and base URL); do not hand-build a root-relative or
  base-specific path. Existing authored legacy MDX HTML is out of scope.
  Rustdoc warning `<div>` blocks in generated API Markdown are governed by
  `api-doc-conventions`, not by this MDX rule.
- **Summary projections in rustdoc; detail in the book**. The generated
  `# Device support` block in the linalg API Markdown and the
  feature-independent `rstsr::device_support` facade page are concise summary
  projections: one short caller-facing availability line for the API block and
  one feature-independent availability/verification statement for the facade
  (no snapshot version/date/source commit, completeness, or reviewed-state
  boilerplate; docs.rs supplies version context); a five-row Markdown table
  `Device | Available forms | Status | Verification` per API (the facade has
  the same table for `eigh` and for `eigvalsh`, with headings linked to
  exact-version API anchors); and at most four short notes covering Faer
  omissions (for
  `eigvalsh`, standard forms accept read-only/owned inputs and do not accept
  mutable views), CPU BLAS per-backend verification and the KML
  stacked-`eigvalsh` exception, CUDA/HIP solver runtime plus 2-D
  builder/subset conditions, and the pinned transfer endpoint `not applicable`.
  CPU BLAS notes scope the tier 2 runtime trigger to `DeviceAccelerate` and
  state that builders have compile-only evidence for successful solves (tier 2
  may run subset-refusal tests; no successful builder solve); the KML builder
  requires caller-set `eigvals_only = true` (`InvalidValue` otherwise; accepted
  calls compute eigenvalues only); Faer standard forms expose the
  optional-triangle overloads `(a, None)`/`(a, Some(uplo))`, which stay on the
  Faer page.
  They link the form-level book device pages and machine JSON; they do not
  repeat snapshot/provenance metadata, ledger counts, evidence IDs, full manual
  logs, exhaustive route definitions, form-key × device expansions, or full
  status/route/verification legends. Curated snapshot version/date/commit and
  reference pins stay on the book detail pages, `capabilities.json`, and manual
  evidence. Detailed book device pages remain form-level and authoritative for
  per-form status, route, conditions, evidence, manual logs, and legends;
  `capabilities.json` carries every record. State caller-facing availability,
  verification, and important
  exceptions once; do not repeat the same condition in caption, table, and
  notes, and do not drop essential callability/error/ownership contracts from
  the anchor docs.

## 4. Self-describing tables

Every capability or support table - generated or authored - carries its own
context:

- **Caption and lead-in** naming the subject and scope, including the version
  or snapshot and any feature/dtype/order assumptions. Generated book detail
  tables use a plain-text caption paragraph immediately before the table; do
  not use HTML `<caption>` or merge the caption into the first row. The
  rustdoc API/facade summary tables use their single caller-facing availability
  line or feature-independent statement and linked API headings as the scope
  context; do not invent per-table captions that repeat it.
- **Explicit row key** (stable form key or concrete device/class label); no
  blank cell means "same as above", no merged cells, no colour- or glyph-only
  semantics, no footnote-only meaning. Use `not verified` / `not applicable`
  explicitly.
- **One fact per cell**; keep status, route, verification and conditions in
  separate columns or fields rather than mixing them.
- **Local legend** immediately before or after the table defining every token,
  abbreviation and symbol used. Closed status and verification vocabularies
  apply; do not rely on a page-level preamble a search snippet would not carry.
- **Completeness state**: say whether the table is exhaustive or an excerpt and
  where the complete view or machine record lives. Counts and percentages state
  their denominator and exclude `not applicable` rows.
- **Provenance**: link the machine record and name the snapshot; for manual
  verification include the recorded environment (host/device, library or
  backend version, date, commit, command) or link the evidence record.
- **Stable row IDs** for generated data, and no tables wider than a screen;
  split by device or operation family, or use a long-form list.
- **Markdown-first rendering**: generated tables are Markdown tables
  (progressive enhancement, no HTML wrappers), and token definitions or
  conditions that would bloat a cell stay in notes directly below the table or
  on the linked detail page. Harness validation and tests reject unnecessary
  HTML/JSX and stale captions/anchors in generated MDX.

## 5. Stable anchors and links

- `book/src/remark-heading-numbering.js` injects section numbers into headings
  at build time, and anchor IDs derive from the numbered heading text. Inserting
  a heading renumbers later anchors and silently breaks deep links to them.
  Heading numbers are decoration, not identity: never cite "section 3.2" or a
  numbered heading ID as a stable link.
- Give any heading or table that is linked externally an explicit stable anchor
  (`## Title {#stable-id}` in MDX) and link that anchor. Keep the same explicit
  anchor in both locales. Generated capability headings and per-device sections
  carry stable anchors; the API `# Device support` heading is a documented
  anchor.
- Avoid renaming a heading that is a documented anchor. When moving a page,
  preserve its URL with a Docusaurus redirect.
- Use meaningful link text, not bare "here"; keep links to exact-version docs.rs
  pages, never `/latest`. Tracked pages must not cite workspace-local paths or
  scratch locations; cite tracked files or public URLs.
- In generated Markdown pages, use relative Markdown links for book pages
  (resolved by Docusaurus under the active locale/base URL) and
  `pathname:///data/capabilities.json` for the static JSON; never use
  root-relative `/docs/...` links or JSX link components in generated MDX.
- The generated rustdoc API block links its Device cells to the absolute book
  class detail pages, and the facade links its two API headings to the
  exact-version docs.rs `#device-support` anchors, its Device cells to the
  absolute book detail pages, and `capabilities.json` at the public site URL,
  because docs.rs renders both outside the book's base path.

## 6. Commands and checks

Run these from `book/`. Pre-merge checks stay offline; `docs:release` is a
separate post-publication gate.

| Command | When | What it checks |
| --- | --- | --- |
| `npm run docs:generate` | after a ledger, locale, renderer, or API-block change | regenerates all checked-in projections deterministically |
| `npm run docs:check` | every pre-merge change | schema/vocabulary/reference/evidence validation and generated-output freshness |
| `npm run docs:test` | every pre-merge change | harness tests: determinism, Markdown-first/no-HTML checks, summary-first API/facade invariants and freshness, book detail facts, failure cases, rendering, locales, links |
| `npm run docs:translations -- --base <git-base>` | every pre-merge change touching docs/dev pages | changed English page has a mapped zh-hans counterpart added or changed against the git base |
| `npm run docs:release` | after publication, as the release gate | exact workspace version, docs.rs targets and targeted API content; network access is allowed only for this release gate |
| `npm run build` | page, sidebar, or listing change | production Docusaurus build for all locales with no warnings or broken links |

`<git-base>` is the git ref/commit the change is measured against (for example
the merge-base or integration base commit). Build and listings mechanics,
including the listing tests and the no-warning requirement, are in
`book/dev/doc-guide.mdx`. The API-doc side - generated block content, linalg
`doc_draft` and doctests - is enforced by skill `api-doc-conventions` §5.2 and
§11.

## 7. Review and acceptance

- **Semantic review**: an independent reviewer (not the author) checks every
  factual claim against the ledger, source and tests: status, route,
  verification, conditions, failure modes, numerical caveats, version labels,
  and table captions, legends, completeness and scope. Generation proves
  consistency with the ledger, not that the ledger is true.
- **Translation review**: an independent reviewer checks parity and localized
  labels; the translation checker only proves that a counterpart changed. Do not
  certify a page reviewed while either review is pending.
- **Maintainer acceptance**: the maintainer gives final acceptance before merge.
  Record `reviewed: partial` until both reviews and final acceptance are done;
  do not self-assign `reviewed: true`. Do not state "tested", "verified" or
  "officially supported" beyond the evidence level and scope recorded.
- **AI provenance**: AI drafting/editing is permitted under truthful
  `ai_generated`/`translated` metadata, independent semantic review, and final
  maintainer acceptance. Provenance is never overstated: an AI-edited page that
  was human-written is `partial`, and a translated page is `translated`.
