---
sidebar_label: 0019 - Capability ledger documentation
sidebar_position: 19
rstsr_meta:
  date: 2026-12-16
  rstsr_version: "0.11.0-alpha.1"
  ai_generated: true
  reviewed: partial
---

# ADR 0019 - Capability ledger for device-support documentation

*Recorded 2026-12-16; independent review pending final maintainer acceptance.*

## Context

RSTSR exposes one API surface over several concrete device types: the serial
CPU reference, Faer, six CPU BLAS libraries (`DeviceOpenBLAS`, `DeviceMKL`,
`DeviceBLIS`, `DeviceAOCL`, `DeviceKML`, `DeviceAccelerate`), CUDA and HIP,
plus transfer endpoints such as pinned host memory. What a given API form can
do differs by concrete device type and by call form: implementations are
absent for some devices, routes and runtime requirements differ, and some
backends support only part of a form family (for example KML's 2-D-only
`eigvalsh` and Faer's missing generalized `eigvalsh`). Verification evidence is
a further separate fact: CPU CI runs some backends, other backends are verified
manually, and GPU suites are compiled in CI without a hardware runner.

Today this support is described in hand-written readmes, device-crate pages and
book prose. The copies drift from code and tests, and an omitted device is
indistinguishable from an unsupported one. Two structural facts make
hand-written item pages insufficient: a docs.rs build compiles only a feature
subset, so its implementor list is not the full device list, and the book is a
separate build that cannot be the API page's authority. A reader comparing
devices and a machine consumer asking whether a form works on a given device
need the same versioned, evidence-backed answer.

## Decision

### 1. One checked-in capability ledger is the source of truth

Device support is recorded in a checked-in structured capability ledger with a
versioned schema. The factual unit is one record per **semantic API form ×
concrete device type**. Each record carries stable identity and API/form keys,
the exact concrete device type, implementation status, route, verification,
structured conditions, lifecycle, evidence, and a reason for any gap or
condition. Snapshot metadata - schema version, workspace version, source commit
and date, included scope, reference pins - is curated with the data and
versioned with the generator. Trait impls and tests seed the ledger; they do
not replace it, and an implementation found without a record is reported as a
candidate rather than published as support. Feature-dependent aliases such as
`DeviceCpu` and `DeviceBLAS` resolve to concrete types and are never ledger
rows.

### 2. Public device classes, backend detail, and closed vocabularies

Public presentation uses exactly five device classes: **Serial**, **Faer**,
**CPU BLAS**, **CUDA**, and **HIP**. CPU BLAS is one public class; summary
views keep it compact (one class row in rustdoc/facade projections, or the
per-form grouped rows of book detail pages), while its concrete backends remain
individual ledger records and are exposed wherever evidence or behavior
differs, including on a CPU BLAS detail view. A grouped class value never
implies uniform implementation or verification across its concrete backends;
where a class summary excludes a backend gap (for example, KML's stacked
`eigvalsh` omission), the summary states the exclusion explicitly and scopes
its status to the listed available forms.

Implementation status and verification are separate closed vocabularies.

- **Status**: `implemented`, `conditional`, `not implemented`,
  `not applicable`. Status states callability only; it does not imply runtime
  verification, numerical identity, or performance. `conditional` names a
  reason a call may be rejected while a route exists; `not implemented` means
  no usable route for the semantic form - either no trait implementation
  (normally a compile-time failure) or an explicit named runtime refusal (for
  example KML's 2-D-only `eigvalsh` refusing stacked input), whose failure mode
  is recorded; `not applicable` means the operation has no meaning for that
  device's role. Form-specific differences are split into records rather than
  compressed into a `partial` status.
- **Verification**: `runtime-CI`, `runtime-manual`, `host-CI-only`,
  `compile-only`, `not verified`. `runtime-CI` means the test ran on matching
  hardware in CI; `runtime-manual` requires a recorded host/device,
  backend/library version, date, commit, and reproduction command;
  `host-CI-only` covers host-side logic without device execution;
  `compile-only` means compiled but not executed; `not verified` means no
  recorded evidence at a stated level. `compile-only` and `host-CI-only` are
  not runtime verification. "Not tested" is not a token, and an unqualified
  "supported" is not a status: "officially supported" is a policy-derived
  statement (implemented for documented forms, conditions and failure modes
  documented, runtime evidence at a stated level) layered over the facts.

Route (specialized, generic, fallback chain, composed, emulated), conditions
(feature/crate, runtime library, hardware, dtype, shape, layout, compute
policy, workspace), lifecycle (active, deprecated, removed), and evidence
(source, tests, CI tier, manual record, exemption) are separate fields. A
transfer endpoint such as `DeviceCudaPinned` has no compute operation traits:
for compute operations its status is `not applicable`, not `not implemented`,
and its transfer role is recorded separately.

### 3. One ledger generates checked-in rustdoc, book, and machine views

Three projections are generated deterministically from the same records and
checked in:

- **rustdoc**: the `# Device support` block for full-tier anchors and the
  feature-independent `rstsr::device_support` facade page, materialized in
  authored or generated Markdown before publication; never resolved at docs.rs
  build time. Both are concise summary projections: one short caller-facing
  availability line (API) or feature-independent availability/verification
  statement (facade), one five-row `Device | Available forms | Status |
  Verification` table per API (rows in public class order, Device cells linked
  to the class detail pages), at most four short notes covering important
  exceptions, and links to the book detail pages and machine JSON. The facade
  carries the same two tables under headings linked to exact-version API
  anchors and shared notes. They carry no snapshot version/date/source commit,
  completeness, or reviewed-state boilerplate because docs.rs supplies version
  context; curated snapshot/provenance and reference pins stay on the book
  detail pages, `capabilities.json`, and manual evidence. Routes, per-form
  conditions, evidence IDs, full manual logs, ledger counts, and legends are
  not repeated in rustdoc.
- **book**: bilingual device-first pages - an index plus per-device views, with
  a CPU BLAS detail - and a feature-independent facade device-support page.
  The book device pages are the form-level authoritative detail views: per-form
  status/route/verification, conditions, evidence, manual logs, KML exceptions,
  captions, and legends live there. Generated book pages are Markdown-first
  MDX: Markdown tables with plain-text captions, explicit heading anchors,
  relative Markdown links, and Docusaurus admonitions. HTML/JSX is emitted only
  when a requirement cannot be expressed in Markdown; the static capability
  JSON is linked as `pathname:///data/capabilities.json`.
- **machine**: a versioned capability JSON with the resolved records, legends,
  counts, snapshot metadata, and checksum.

Generation is offline, deterministic, and uses no new npm dependencies;
snapshot versions, commits, and dates are curated inputs, never wall-clock time
or ambient `HEAD`. The harness validates schema closure, unique IDs, API and
device references, concrete per-backend coverage, mandatory reasons, evidence
paths, CI-versus-runtime rules, manual-run metadata, absence of `/latest` links
and workspace-local paths, and checks that checked-in outputs are fresh. CI
fails on a stale output, so a capability change and its ledger record must land
together. Generated files and marked regions are never hand-edited; the ledger
or generator is the edit point.

### 4. The API and facade blocks are self-contained summaries

The generated block follows skill `api-doc-conventions`: it is placed after the
row/column-major notice and before overloads/parameters, accounts for all five
public device classes regardless of the docs.rs feature set, and states the
caller-facing availability contract, verification level, and important
exceptions without requiring docs.rs to resolve the ledger. The generated
layout is summary-first: one short caller-facing availability line (for example
`Availability and verification across all public device classes.`), one compact
five-row Markdown table `Device | Available forms | Status | Verification` in
public class order, and at most four short notes. Device cells link the class detail
pages and name only the class; Available forms uses human-readable forms, not a
form-key × device expansion; Status and Verification are plain closed-vocab
tokens. There is no Route column and no full status/route/verification legend.
The notes cover relevant Faer omissions and, for `eigvalsh`, that the standard
forms accept read-only/owned inputs and do not accept mutable views (the
`eigh` note is unchanged); CPU BLAS per-backend verification and the KML
stacked-`eigvalsh` exception (the CPU available-forms cell explicitly
excludes KML stacked forms and the status applies only to the listed available
forms); CUDA/HIP solver runtime and 2-D builder/subset conditions; and the
pinned transfer endpoint `not applicable` (never `not implemented`). For
`eigh`, Faer lists standard and generalized only, CPU all four forms, and
CUDA/HIP all four conditional; for `eigvalsh`, Faer lists standard 2-D/stacked
only, CPU all available forms with KML stacked excluded, and CUDA/HIP all five
conditional. The facade `rstsr::device_support` page uses the same rows in two
tables under headings linked to exact-version API anchors, one
feature-independent availability/verification statement (no snapshot/reviewed
boilerplate), four shared notes, and book/JSON links; it does not carry the
concrete device register, source reference dump, manual logs, evidence
register, or duplicated legends.

Self-contained here means the summary states device availability, verification,
and important exceptions without a docs.rs reader needing the ledger; it does
not mean every route, condition, evidence ID, or manual command is copied into
rustdoc. The rustdoc summaries carry no snapshot version/date/source commit,
completeness, or reviewed-state boilerplate; docs.rs supplies version context,
and curated snapshot metadata, reference pins, and manual evidence remain on
the book detail pages, in `capabilities.json`, and in the evidence records.
Form-level status/route/conditions/evidence, manual logs, and per-table
legends remain authoritative in the linked book detail pages, and the complete
record set remains in `capabilities.json`. Avoid duplicated detail: do not
repeat snapshot/reviewed metadata, ledger counts, evidence IDs, full manual
logs, exhaustive route definitions, or the same condition across caption,
table, and notes; this does not remove essential callability, error, ownership,
layout, or example contracts elsewhere in the anchor docs. Absence is never inferred from docs.rs
features, and minimal-tier variants link to the anchor's block rather than
repeating it. API links use the exact version derived from the workspace
version in root `Cargo.toml`, never `/latest`; an unpublished version is
labelled unavailable or unreleased instead of silently linking another version.
Detailed device API contracts remain owned by the device crates.

### 5. English is canonical; zh-hans parity is required in the same change

The English book is canonical. Every new or changed published English page
under `book/docs/` or `book/dev/` has its mapped zh-hans counterpart created or
updated in the same change; untouched legacy pages that never had a translation
are not retroactively required. Generated tables localize labels, captions and
legends over shared facts: numbers, statuses, row keys, anchors, and links stay
identical between locales, and a translation never becomes an independent
source of facts. A diff-based translation check requires a changed English page
to have a changed or added counterpart against a git base; semantic translation
review remains a review gate rather than a script verdict. Generated book pages
share the same Markdown structure in both locales (headings, anchors, Markdown
tables, relative links, and `pathname:///data/capabilities.json`); harness
validation rejects unnecessary HTML/JSX and checks table/row/link parity. The
rustdoc API/facade summary projections are English rustdoc pages; they link the
localized book detail pages and shared JSON and carry no independent locale.

### 6. Provenance, review, and acceptance

Book metadata is truthful. `rstsr_version` is the documented source baseline
from root `Cargo.toml` (prerelease versions accepted); `date` records content
change and `reviewed` records review state separately. Generated book pages
and `capabilities.json` emit metadata from the curated snapshot and workspace
version; rustdoc API/facade summaries carry no snapshot/reviewed metadata
(docs.rs supplies version context). `ai_generated` and
`translated` reflect how the page was produced. AI drafting and editing of book
or API prose is allowed under these conditions: truthful provenance,
independent semantic review of every capability claim against the ledger,
source, and tests, and final maintainer acceptance. `reviewed` remains
`partial` while independent review or maintainer acceptance is pending; no
author marks their own unreviewed page `reviewed: true`.

## Considered

- **Hand-written support tables in each readme, device page, and book page.**
  Rejected: facts are duplicated across surfaces, drift immediately, and cannot
  carry per-backend evidence or a freshness check. The book and docs.rs views
  already disagree with source because no single record owns the claim.
- **Infer support from docs.rs builds or trait impls at docs.rs time.**
  Rejected: docs.rs compiles one feature subset and cannot see the book or
  ledger; inferring absence from that build publishes false "not implemented"
  claims, and trait presence alone cannot supply route, conditions, or
  verification. Rustdoc JSON and test inventories are verification seeds, not
  the source of device claims.
- **A ledger at device-class granularity only.** Rejected: grouping CPU BLAS
  into one factual row erases real per-library differences (KML's 2-D-only
  `eigvalsh`, differing runtime libraries and evidence) and would let a class
  row imply uniform official support. The class remains a presentation view.
- **A wide function × device matrix as the canonical book view.** Rejected: it
  cannot show forms, routes, verification, or reasons, grows in both directions
  and becomes unreadable; per-device pages are primary, a small index is
  secondary, and the JSON holds the complete data.
- **A single `supported`/`partial` status vocabulary.** Rejected: it conflates
  implementation with verification and conditions, invites unqualified support
  claims, and hides whether evidence is runtime, compile-only, or absent.
  Separate closed status and verification vocabularies keep each fact checkable.
- **Hand-written book mirror first, scripted generation later** (the NumPy
  differences precedent). Rejected: the form × device surface is structured and
  drifts immediately, so generation from the start is cheaper than auditing a
  manual mirror.
- **Resolving generated blocks from the ledger at docs.rs build time.**
  Rejected: docs.rs has no book, ledger, or network access; the block must be
  checked in for the API page to be self-contained and renderable.
- **Letting translations lag or maintaining separate translated facts.**
  Rejected: the Chinese pages become a second, stale source of truth.
  Localizing labels over shared generated facts in the same change keeps parity
  cheap and reviewable.
- **Adding `preview` or other stability states to the status vocabulary.**
  Rejected: pre-release and stability are version/release facts, not device
  implementation states; they belong in the version banner and explicit
  stability metadata.

## Consequences

- A capability change has one update path: change code and tests, update the
  ledger record (including evidence and reasons), run `npm run docs:generate`,
  review the ledger and generated diff together, translate changed English
  pages, and run the checks. A code implementation without a ledger record or a
  stale checked-in block is a CI failure, not a silent documentation gap.
- The ledger becomes a code-like review surface: reviewers inspect both the
  record and its generated views. Generation proves consistency with the
  ledger; it does not prove the ledger is true, so evidence and independent
  semantic review remain required.
- Adding a device or API family requires a device-register entry, form records,
  evidence, and a per-device view, not only a trait impl. Detailed backend
  behavior stays owned by device crates and is linked rather than copied into
  every item page.
- Device support in book and API views is versioned: `rstsr_version` tracks the
  workspace baseline from root `Cargo.toml` in book pages and JSON, generated
  book pages show version and snapshot date, rustdoc summaries omit snapshot
  metadata (docs.rs supplies version context), and links point to exact-version
  API docs. Unpublished versions must be labelled rather than linked through
  `/latest`, and the release gate re-checks version labels and links.
  Historical ADR metadata is not rewritten.
- The API-doc policy scope is surface-neutral: `rstsr-core` and
  `rstsr-linalg-traits` are the current enforced surfaces; device crates adopt
  the policy before generated blocks become normative on their docs. Existing
  untouched linalg functions are not retroactively required to have `doc_draft`
  twins until a campaign or change reaches them.
- Current implementation paths are consequences of the roles above and may
  evolve without amending the decision: harness under `book/docs-harness/`
  (schema, ledger data, locales, renderers, tests); authored linalg Markdown
  under `rstsr-linalg-traits/src/docs/` with marked generated regions; facade
  device-support docs at `rstsr/src/docs/device_support.md`; book pages under
  `book/docs/reference/device-support/` with mapped zh-hans pages; machine JSON
  at `book/static/data/capabilities.json`. Schema field names are implementation
  detail; the single-source, evidence-truthfulness, generation, and review
  invariants are not.
- Until the ledger covers every API family, generated pages declare their scope
  and completeness; an API outside the recorded scope is not implied
  unsupported. Expanding coverage is a matter of adding records and running the
  same generation, without a second mechanism.
- AI-assisted documentation is permitted but not self-certifying: pages carry
  truthful provenance, `reviewed: partial` until independent review and
  maintainer acceptance, and capability claims are never stated more strongly
  than the recorded evidence supports.
