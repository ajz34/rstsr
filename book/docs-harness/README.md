# Docs harness: capability ledger and generated device-support views

This directory is the single source of truth for RSTSR's `eigh` / `eigvalsh`
device-support claims and for every generated projection of those claims:

- the `# Device support` sections in the API documentation of `EighAPI` and
  `EigvalshAPI`;
- the `rstsr::device_support` rustdoc module page;
- the bilingual book pages under `/docs/reference/device-support/`;
- the machine-readable `book/static/data/capabilities.json`.

Policy lives in `rstsr-agents/adr/adr-0019-capability-ledger-docs.md` and the
`book-doc-conventions` / `api-doc-conventions` skills. Generated files must not
be edited by hand: change the ledger or the locale files, then regenerate.

## Commands

Run from `book/`:

| Command | What it does |
| --- | --- |
| `npm run docs:generate` | Validates ledger + implementors, then rewrites all generated projections. Offline and deterministic. Does not require user-page metadata freshness. |
| `npm run docs:check` | Validates ledger, implementor scan, user-page `rstsr_version` metadata, repository wiring, generated-output semantics, and freshness. Writes nothing. |
| `npm run docs:test` | Runs the Node test suite in `test/*.test.mjs`. |
| `npm run docs:translations -- --base <commit-ish>` | Requires every changed English user-facing page to land with its updated zh-hans counterpart. |
| `npm run docs:release` | Required **post-publication** verification gate against docs.rs and the deployed book site (`crate-publish` skill). Do not run in normal PR CI and do not run before the release tag and published artifacts are live. |

`--base` is mandatory for `docs:translations`: in CI the workflow switches
explicitly on the event. `pull_request` uses the PR base SHA, `push` uses the
push event's `github.event.before` commit, and `workflow_dispatch`/other events
use an explicit `HEAD^` fallback; any absent, all-zero, unavailable, or
unvalidated base falls back to `HEAD^` (then `HEAD` at a root commit). Local
checks can pass a chosen commit or `HEAD^`; `HEAD^` alone is not used for
multi-commit pushes. The wiring validator checks this script and the event-path
filters for evidence inputs.
The checker maps
`book/docs/**` → `book/i18n/zh-hans/.../current/**`, `book/dev/**` →
`...-dev/current/**`, and canonical `rstsr-agents/adr/**` → the translated ADR
under `...-dev/current/adr/**`.

## Directory layout

```
book/docs-harness/
├── data/                 curated inputs (the ledger)
│   ├── snapshot.json     version source, snapshot date/commit, reference pins, scope, public URLs
│   ├── devices.json      public classes, 11 concrete devices, transfer endpoint, aliases
│   └── eigh.json         99 records, forms, evidence register
├── locales/              en.json + zh-hans.json, structurally mirrored
├── render/               pure derivation and renderers
│   ├── common.mjs        locale lookup, Markdown helpers, SHA-256
│   ├── ledger.mjs        model construction and derived facts
│   ├── views.mjs         Markdown tables, legends, conditions, evidence views
│   ├── summary.mjs       shared summary rows, notes, and links for rustdoc
│   ├── api-block.mjs     summary-first API `# Device support` block (Markdown)
│   ├── book-pages.mjs    bilingual Markdown-first book detail pages (MDX)
│   ├── facade-page.mjs   summary-first `rstsr::device_support` page (plain Markdown)
│   ├── capabilities.mjs  machine JSON + checksum
│   ├── outputs.mjs       output set and marker replacement
│   └── validate.mjs      ledger, metadata, wiring, source-scan, output validators
├── generate.mjs          default generate, --check, --validate
├── check-translations.mjs
├── check-release.mjs     post-publication release-target registry and verification
├── workspace-release.mjs workspace version, release-tag state, exact-version docs.rs URLs
├── schema.json           JSON Schema for capabilities.json
└── test/                 node:test suites
```

### Inputs

- `data/snapshot.json`: snapshot date, full 40-character source commit, pinned
  NumPy and Array API versions, scope names, version source, and public bases.
  The workspace version is read from root `Cargo.toml`; it is not duplicated
  here. `site_base` is the deployed site root (`.../rstsr`), used for static
  assets such as `data/capabilities.json`; `book_base` is the deployed user-doc
  root (`.../rstsr/docs`), matching Docusaurus `routeBasePath: 'docs'`.
  The snapshot `source_commit` is curated independently from manual evidence:
  manual evidence records the full 40-character commit actually tested and may
  differ from the snapshot source commit.
- `data/devices.json`: five public compute classes, concrete device rows
  (`role: "compute"`), one transfer endpoint (`DeviceCudaPinned`,
  `role: "transfer"`, no compute class/page), feature notes, docs.rs paths,
  source references, and the alias register (`DeviceCpu`, `DeviceBLAS`,
  `DeviceHipPinned`).
- `data/eigh.json`: nine forms and the exhaustive 9 × 11 = 99 records, plus the
  evidence register. Every record is one form × concrete device and carries
  closed-vocabulary `status`, `route`, `verification`, `gap_kind`, optional
  `reason`, `behavior` keys, structured `conditions`, and evidence IDs. Form
  `call_forms` are shared; an optional `device_call_forms` map overrides the
  call-form cell for one device (currently the Faer optional-triangle
  overloads, so other device pages keep the generic forms).
- `locales/en.json` and `locales/zh-hans.json`: all human prose. Structure and
  placeholder sets must match; status/route/verification tokens remain plain
  English values in both locales. Evidence IDs and form keys may contain dots;
  locale lookup resolves literal dotted keys before nested objects.

### Generated outputs

- `rstsr-linalg-traits/src/docs/eigh.md` and `eigvalsh.md`: only the text
  between `<!-- BEGIN/END GENERATED: device-support -->`, plus the exact-version
  `order_semantics` docs.rs link. Surrounding prose is hand-maintained. The
  block is a concise summary projection: one short caller-facing availability
  line (with book/JSON links; no snapshot version/date/commit, completeness, or
  reviewed-state boilerplate), one five-row Markdown table
  `Device | Available forms | Status | Verification` in public class order
  (Device cells link class detail pages), and four short notes
  (Faer omissions, including the `eigvalsh` read-only/owned input restriction
  and absent mutable views; CPU BLAS per-backend verification and KML stacked
  `eigvalsh` exception; CUDA/HIP solver runtime and 2-D builder/subset
  conditions; pinned transfer endpoint). It carries no Route column, form-key
  expansion, full legends, evidence register, ledger counts, or manual logs.
- `rstsr/src/docs/device_support.md`: plain Markdown consumed by
  `rstsr::device_support`; it must stay JSX-free and link only with absolute
  public URLs because rustdoc renders it outside Docusaurus. It carries one
  feature-independent availability/verification statement, the same five-row
  summary table for `eigh` and for `eigvalsh` under headings linked to their
  exact-version API anchors, four shared notes, and book/JSON links; it carries
  no snapshot/completeness/reviewed metadata and does not carry the full
  concrete device register, manual logs, evidence register, or duplicated
  legends.
- `book/docs/reference/device-support/{index,serial,faer,cpu-blas,cuda,hip}.mdx`
  and their zh-hans counterparts, plus `_category_.json` files. The index page
  uses `slug: "/reference/device-support"` (served under `/docs/`). Generated
  book pages are Markdown-first MDX: front matter, Docusaurus warning
  admonition, explicit heading anchors, Markdown tables with plain-text
  caption/scope paragraphs, Markdown bullets/nested bullets, and normal
  relative Markdown links (the index uses `./device-support/<slug>` because its
  route has no trailing slash; class pages use `./<slug>` and `../device-support`).
  The static JSON is linked as `pathname:///data/capabilities.json`; Docusaurus
  resolves it under the active locale and base URL. No HTML table trees, JSX
  components, `useBaseUrl`, or `data-*` attributes are emitted; HTML/JSX is only
  acceptable when a requirement cannot be expressed in Markdown.
- `book/static/data/capabilities.json`: deterministic machine projection with a
  SHA-256 checksum over the document text with the top-level `checksum` field
  omitted (two-space indentation, trailing newline). Its `forms` entries carry
  the generic `call_forms` and, when a device overrides them, the matching
  `device_call_forms` map (Faer's optional-triangle overloads).
  `schema.json` describes it.

## Source of truth and invariants

- **Summary-first rustdoc, detailed book/JSON.** The API `# Device support`
  block and the `rstsr::device_support` facade page state the caller-facing
  availability contract, verification level, and important exceptions, then
  link details. Rustdoc does not repeat snapshot version/date/source commit,
  completeness or reviewed-state boilerplate (docs.rs supplies version
  context), ledger counts, evidence IDs, full manual logs, exhaustive route
  definitions, or the same condition across
  caption/table/notes; essential callability/error/ownership contracts
  elsewhere in the anchor docs are unaffected. The generated five-row table is
  `Device | Available forms | Status | Verification`; Device cells link the
  class detail page and name only the class (`CPU BLAS`), Available forms is
  human-readable, and Status/Verification are plain closed-vocabulary tokens.
  Rows: Serial has none; for `eigh`, Faer lists standard + generalized, CPU
  lists all four, and CUDA/HIP list all four as `conditional`; for `eigvalsh`,
  Faer lists standard 2-D + stacked only, CPU lists all available forms with
  KML stacked forms explicitly excluded (status applies to the listed forms),
  and CUDA/HIP list all five as `conditional`. CPU verification is plain
  `runtime-CI` with the per-backend note linked; Faer omissions, the `eigvalsh`
  standard-form input restriction (read-only/owned inputs accepted; mutable
  views not accepted), and the KML stacked-`eigvalsh` refusal (`InvalidLayout`)
  are explicit. CPU BLAS notes scope the tier 2 trigger to `DeviceAccelerate`
  and state that builder forms have compile-only evidence for successful solves
  (tier 2 may execute builder subset-refusal tests; no successful builder solve
  is recorded). The KML builder requires caller-set `eigvals_only = true` and
  refuses omitted or false values with `InvalidValue`; its accepted calls
  compute eigenvalues only, while the 2-D tuple forms still compute and discard
  eigenvectors. Faer standard forms expose the optional-triangle overloads
  `(a, None)` and `(a, Some(uplo))`; those call forms and the overload note
  appear only on the Faer page, not in other devices' call-form cells.
  Curated snapshot version/date/commit, reference pins, and
  manual evidence remain on the book detail pages, in `capabilities.json`, and
  in the ledger evidence records. The form-level book device pages (per-form
  status/route/conditions/evidence, manual logs, KML exceptions,
  captions/legends) and `capabilities.json` remain authoritative.
- **Book detail pages stay detailed and Markdown-first.** The generated index
  and five device pages keep form-level facts, evidence, conditions, manual
  logs, and legends; removing repeated snapshot/legend boilerplate from a book
  table is allowed only when a page-level statement already carries it.
  Generated MDX uses Markdown tables/captions/anchors/relative links and
  `pathname:///data/capabilities.json`; HTML/JSX is rejected unless truly
  necessary.
- The closed verification vocabulary has five values: `runtime-CI`,
  `runtime-manual`, `host-CI-only`, `compile-only`, `not verified`.
  `runtime-CI` and `runtime-manual` are runtime evidence; `host-CI-only` and
  `compile-only` are not. `VERIFICATION_ORDER`, `schema.json`, capabilities
  closed vocabularies/legends, and both locales recognize all five even when the
  current records do not use every value.
- Every evidence entry must be referenced by at least one record and every
  referenced ID must exist. CI evidence must match commands present verbatim in
  its workflow. Each `runtime-CI` command must itself be a `cargo test`
  execution (leading environment assignments such as `RSTSR_DEV=1` are
  allowed; clippy, build, `--no-run`, non-test commands, and shell command
  chains are rejected even if the workflow contains `cargo test` elsewhere) and
  execute tests with `--test-threads=1`; compile-only commands use `--no-run`
  or clippy; host-CI-only runs never count as runtime evidence. A
  `host-CI-only` record must cite a host-CI-only CI entry, and host-CI-only
  evidence may be cited only by `runtime-manual` or `host-CI-only` records.
- Manual evidence must record host, device, driver, libraries, date, commit,
  commands, and outcomes with command indices; `passed = defined - gated_out`.
  Its commit must be a full 40-character git commit recording the actual tested
  revision; it may differ from the curated snapshot `source_commit`, and
  generated CUDA/HIP manual pages must carry it in full. Manual runs are one
  host/configuration and remain `runtime-manual`.
- KML nuances are attached only to the records that exhibit them:
  `kml_stacked_refused` / `kml_gap` on the two stacked `eigvalsh` forms;
  `kml_discard_eigenvectors` only on the two 2-D tuple `eigvalsh` records;
  `kml_builder_no_eigenvectors` only on `eigvalsh.builder`. KML 2-D tuple
  standards and generalized forms name their own solver route (`?SYEVD` and
  `?SYGVD`, respectively). The KML builder does not set `eigvals_only`; the
  caller must set `eigvals_only = true`, omitted or false values are refused
  with `InvalidValue`, and accepted calls compute eigenvalues only. It must not
  inherit the tuple compute/discard behavior.
- Transfer endpoint records are `not applicable` (never `not implemented`), have
  no class, route, behaviors, or conditions, and reference source/test plus
  compile-only CI evidence.
- Implementors are scanned in `rstsr-linalg-traits/src`, `rstsr-core/src`, and
  `crates-device/*/src`. `DeviceBLAS` maps to the six CPU BLAS backends;
  `DeviceCuda` under `crates-device/rstsr-hip/` maps to `DeviceHip` because the
  HIP linalg source is a symlink to the CUDA source. An unregistered device
  token, or a mismatch between source implementors and ledger routes, fails
  generation and `docs:check`.
- User-facing pages under `book/docs` and `book/i18n/.../current` must set
  `rstsr_meta.rstsr_version` to the root workspace version. Generated book
  pages and `capabilities.json` carry the curated snapshot/provenance
  (`reviewed: partial`); the rustdoc API/facade summaries are caller-facing and
  omit snapshot/reviewed boilerplate because docs.rs supplies version context.
  Authored book pages (including `book/dev`) and the root `readme.md` are
  checked for exact-version RSTSR docs.rs links and RSTSR Cargo snippet
  versions; docs.rs badge image URLs such as `https://docs.rs/rstsr/badge.svg`
  are assets, not documentation links, while external NumPy/SciPy reference
  URLs and non-RSTSR docs.rs links (for example `num`) are not rewritten or
  flagged.
  Independent semantic/translation review and maintainer acceptance remain
  pending.
- No generated output may contain `/latest` links, workspace-local/scratch
  paths, or empty table cells. docs.rs links are pinned to the exact workspace
  version.
- The `book-pages` workflow path filters cover every evidence input and trigger
  (source/test paths, crate manifests, the evidence workflows, and the harness
  itself), with identical `push` and `pull_request` lists. Wiring validation
  rejects missing or divergent filters, unsafe translation-base scripts, and
  unchecked evidence commands. The API docs also keep their driver wording
  scoped: CPU BLAS defaults to `evd`/`gvd` and accepts `ev`/`gv`, while CUDA/HIP
  builders accept only `evd`/`gvd`.

## Release checks

`docs:release` is the required **post-publication** gate: run it only after the
release tag is pushed and crates.io, docs.rs, and the deployed book site are
live. It requires the release tag `rstsr-v<version>` to be at `HEAD` (run from
a release checkout/tag, not a moving branch) and local generated freshness and
checksum to pass. It is never a pre-publication claim and does not run in PR or
release CI. It then fetches, with bounded retries and no `/latest` fallback:

- exact-version docs.rs crate roots for `rstsr`, `rstsr-core`,
  `rstsr-linalg-traits`, and every device crate (the root `readme.md` API link
  resolves to the same `rstsr` crate-root destination, so no separate release
  target is duplicated);
- each concrete device item page listed in `devices.json`;
- the `rstsr::prelude::linalg::fn.eigh.html` and `fn.eigvalsh.html` pages,
  checking the `id="device-support"` anchor, five-row summary table, class
  detail links, closed-vocabulary status/verification values, and absence of
  snapshot/completeness/reviewed boilerplate (`Snapshot:`, `snapshot date`,
  `source commit`, `reviewed: partial`, `completeness`, snapshot date/commit,
  manual evidence commits, and any 40-hex commit hash) as well as legacy
  route/legend/evidence/count boilerplate (for example `Device class`,
  `Form key`, `| Route |`, `**Legend.**`, `Evidence register`, `99 records`)
  and any claim that Accelerate builder forms are not executed; the
  `eigvalsh` summary additionally carries the `caller-set eigvals_only`
  wording;
- the `rstsr::device_support` module page, checking its `# Device support`
  anchor, both API headings, the two five-row tables, shared notes, book/JSON
  and exact-version API links, and the same absence of snapshot, manual-commit,
  reviewed/completeness, legacy-legend/evidence, and 40-hex commit prose;
- the deployed book index and CPU BLAS pages, checking Markdown-first anchors,
  relative-link targets, the `pathname` JSON target, `DeviceAccelerate` scope,
  `no successful builder solve`, the caller-set KML `eigvals_only` contract,
  and absence of legacy `data-table`/`data-backend` attributes;
- the public `data/capabilities.json`, byte-for-byte against the local expected
  projection and checksum.

Every failed or not-yet-published target is named in the failure output.
`docs:test` covers release-target registry/exact-version pins, mocked
fetch/validation failures, retries, `/latest` and book-base rejection, checksum
drift, manual-commit/40-hex prohibition, and release-tag gating without network
access. Facade summary freshness is checked locally (`localReleaseChecks`
compares generated facade content and `validateFacadePageText` rejects
structural regressions). The release-check registry is updated whenever the
generated book pages, API/facade summaries, snapshot source commit, or locale
strings change.

## Maintainer-only follow-up

Read the Docs retirement/redirect is a **maintainer-only follow-up and is not
completed by this change**. No docs-harness command retires or redirects the
legacy Read the Docs project; the maintainer must verify the redirect to the
published Docusaurus site, update external links if needed, and only then
retire the old project. Treat any claim that the migration is complete as
inaccurate until that is done.

## Review gate

Generation proves internal consistency with the recorded ledger and evidence;
it does not prove that every claim is true. Until independent review and
maintainer acceptance occur, generated book pages and `capabilities.json` stay
`reviewed: partial`; rustdoc API/facade summaries carry no snapshot/reviewed
metadata. The ledger and evidence must be reviewed before treating publication
as a verified capability statement.
