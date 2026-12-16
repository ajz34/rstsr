import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { execFileSync, spawnSync } from 'node:child_process';
import {
  EVIDENCE_LEVELS,
  ROUTE_ORDER,
  STATUS_ORDER,
  VERIFICATION_ORDER,
  buildModel,
} from '../render/ledger.mjs';
import { buildOutputs, CAPABILITIES_PATH } from '../render/outputs.mjs';
import { renderApiBlock } from '../render/api-block.mjs';
import { renderFacadePage } from '../render/facade-page.mjs';
import {
  markdownHtmlIssues,
  authoredPageVersionIssues,
  bookWorkflowPathIssues,
  bookWorkflowTranslationBaseIssues,
  cargoSnippetVersionIssues,
  rstsrDocsLinkIssues,
  runtimeCiCommandIssue,
  validateAllOffline,
  validateApiBlockText,
  validateBilingualPages,
  validateBookMetadata,
  validateBookPageText,
  validateFacadePageText,
  validateGeneratedOutputs,
  validateLedger,
  validateWiring,
  verificationCiIssue,
} from '../render/validate.mjs';
import { checkTranslations, listChangedPaths, mapEnToZh } from '../check-translations.mjs';
import { commitAll, git, initGitRepo, tempDir, writeFiles } from './helpers.mjs';

const BOOK_EN = 'book/docs/reference/device-support';
const BOOK_ZH = 'book/i18n/zh-hans/docusaurus-plugin-content-docs/current/reference/device-support';
const model = buildModel();
const built = buildOutputs(model).files;
const fresh = () => new Map([...built].map(([rel, entry]) => [rel, { ...entry }]));
const page = (rel, files = built) => files.get(rel).content;
const mutate = (rel, fn) => {
  const files = fresh();
  files.get(rel).content = fn(files.get(rel).content);
  return files;
};
const check = (files) => validateGeneratedOutputs(model, files);
const expectIssue = (issues, pattern, label) => {
  assert.ok(issues.some((issue) => pattern.test(issue)), `${label}: expected issue matching ${pattern}, got:\n${issues.join('\n')}`);
};

test('full offline check passes on the checked-in tree', () => {
  assert.deepEqual(validateLedger(model), []);
  assert.deepEqual(validateAllOffline({ model, files: built, includeFreshness: true }), []);
  assert.deepEqual(validateWiring({ rootDir: model.rootDir, version: model.version }), []);
  assert.deepEqual(validateBookMetadata({ rootDir: model.rootDir, version: model.version }).issues, []);
});

test('verification vocabulary and host-CI-only record rule are recognized, not silently rejected', () => {
  assert.deepEqual(VERIFICATION_ORDER, ['runtime-CI', 'runtime-manual', 'host-CI-only', 'compile-only', 'not verified']);
  assert.deepEqual(ROUTE_ORDER, ['specialized', 'composed', 'generic', 'fallback chain', 'emulated', 'none']);
  assert.deepEqual(STATUS_ORDER, ['implemented', 'conditional', 'not implemented', 'not applicable']);
  assert.deepEqual(EVIDENCE_LEVELS, ['runtime-CI', 'host-CI-only', 'compile-only']);
  const caps = JSON.parse(page(CAPABILITIES_PATH));
  assert.deepEqual(caps.closed_vocabularies.verification, VERIFICATION_ORDER);
  assert.deepEqual(Object.keys(caps.legends.verification), VERIFICATION_ORDER);
  assert.equal(caps.legends.verification['host-CI-only'].includes('not runtime evidence'), true);
  assert.equal(model.t.en('legends.verification.host-CI-only').includes('not runtime evidence'), true);
  assert.equal(model.t['zh-hans']('legends.verification.host-CI-only').includes('运行时证据'), true);
  // A future host-CI-only record with matching host-CI-only evidence is valid.
  assert.equal(verificationCiIssue('host-CI-only', ['host-CI-only']), null);
  assert.equal(verificationCiIssue('host-CI-only', []), 'host-CI-only records must reference a host-CI-only CI evidence entry');
  assert.equal(verificationCiIssue('host-CI-only', ['compile-only', 'runtime-CI']), 'host-CI-only records must reference a host-CI-only CI evidence entry');
  assert.equal(verificationCiIssue('runtime-CI', ['host-CI-only']), 'runtime-CI records must reference a runtime-CI CI evidence entry');
  assert.equal(verificationCiIssue('compile-only', ['host-CI-only']), 'compile-only records must reference a compile-only CI evidence entry');
  assert.equal(verificationCiIssue('not verified', []), null);
  assert.equal(verificationCiIssue('runtime-manual', []), null);
  // The ledger validator rejects unknown verification tokens.
  const broken = buildModel();
  broken.records[0].verification = 'supported';
  const ledgerIssues = validateLedger(broken);
  assert.ok(ledgerIssues.some((issue) => /verification|supported|vocabulary/.test(issue)), ledgerIssues.join('\n'));

  // Full-model coverage: every verification level validates on a matching record,
  // including a future host-CI-only record with host-CI-only CI evidence.
  const levelRecords = {
    'runtime-CI': 'eigh.standard@DeviceOpenBLAS',
    'runtime-manual': 'eigh.standard@DeviceCuda',
    'compile-only': 'eigh.standard@DeviceMKL',
    'not verified': 'eigh.standard@DeviceCpuSerial',
  };
  for (const verification of VERIFICATION_ORDER) {
    const candidate = buildModel();
    if (verification === 'host-CI-only') {
      const record = candidate.recordMap.get('eigh.standard@DeviceFaer');
      record.verification = 'host-CI-only';
      record.evidence = ['source.faer', 'test.faer', 'ci.tier3-cuda-host'];
      assert.equal(candidate.evidenceMap.get('ci.tier3-cuda-host').verification, 'host-CI-only');
    }
    assert.deepEqual(validateLedger(candidate), [], `${verification}: full-model validation should pass`);
    if (levelRecords[verification]) {
      assert.equal(candidate.recordMap.get(levelRecords[verification]).verification, verification);
    } else {
      assert.equal(candidate.recordMap.get('eigh.standard@DeviceFaer').verification, 'host-CI-only');
    }
  }
  // A host-CI-only record must cite host-CI-only CI evidence, not runtime/compile-only evidence.
  const badHostRecord = buildModel();
  const faerRecord = badHostRecord.recordMap.get('eigh.standard@DeviceFaer');
  faerRecord.verification = 'host-CI-only';
  expectIssue(validateLedger(badHostRecord), /host-CI-only.*evidence|cites runtime-CI/, 'host-CI-only record with non-host-CI-only evidence');
  // Host-CI-only evidence cannot be promoted by a runtime-CI record.
  const promoted = buildModel();
  promoted.recordMap.get('eigh.standard@DeviceOpenBLAS').evidence.push('ci.tier3-cuda-host');
  expectIssue(validateLedger(promoted), /host-CI-only evidence .* outside a runtime-manual or host-CI-only record/, 'host-CI-only evidence on a runtime-CI record');
});

test('generated Markdown-first pages reject HTML, JSX, attributes, and unresolved expressions', () => {
  for (const [fragment, pattern] of [
    ['<table><tr><td>x</td></tr></table>', /HTML\/JSX tag/],
    ['<Link to="/x">x</Link>', /HTML\/JSX tag/],
    ['import Link from "@docusaurus/Link";', /import statements/],
    ['[x](useBaseUrl("/x"))', /useBaseUrl/],
    ['<div className="x">x</div>', /HTML\/JSX tag/],
    ['<span data-table="x">x</span>', /HTML\/JSX tag/],
    ['<span style="color:red">x</span>', /HTML\/JSX tag/],
    ['{{foo}}', /MDX expression/],
  ]) {
    const issues = markdownHtmlIssues('test.mdx', fragment);
    expectIssue(issues, pattern, fragment);
  }
  assert.deepEqual(markdownHtmlIssues('test.mdx', 'A normal `a < b` code span and {#anchor} and | table |'), []);
  const htmlSuspect = mutate(`${BOOK_EN}/index.mdx`, (t) => `${t}\n<table><tbody><tr><td>legacy</td></tr></tbody></table>\n`);
  expectIssue(check(htmlSuspect), /HTML\/JSX|Markdown-first/, 'HTML table injection');
  const jsxSuspect = mutate(`${BOOK_EN}/serial.mdx`, (t) => t.replace('## Form coverage', 'import Link from "@docusaurus/Link";\n\n## Form coverage'));
  expectIssue(check(jsxSuspect), /import statements/, 'JSX import injection');
});

test('book page validation catches caption, anchor, link, row, and content regressions', () => {
  const index = `${BOOK_EN}/index.mdx`;
  expectIssue(check(mutate(index, (t) => t.replace('{#device-register}', ''))), /anchor|heading/i, 'missing anchor');
  expectIssue(
    check(mutate(index, (t) => t.replace('**RSTSR 0.11.0-alpha.1, snapshot 2026-12-16 — device register (crate, feature, runtime, docs).**', 'RSTSR device register.'))),
    /caption|table/i,
    'missing caption',
  );
  expectIssue(check(mutate(index, (t) => t.replaceAll('pathname:///data/capabilities.json', '/data/capabilities.json'))), /link|captions|pathname/i, 'root-relative JSON link');
  expectIssue(
    check(mutate(index, (t) => t.replace('./device-support/serial#device-register', './serial#device-register'))),
    /link|relative|resolve|target/i,
    'broken ./serial relative link from index',
  );
  expectIssue(
    check(mutate(index, (t) => t.replace('./device-support/serial#device-register', '/docs/reference/device-support/serial#device-register'))),
    /link|relative|root/i,
    'root-relative link bypassing baseUrl',
  );
  expectIssue(
    check(mutate(index, (t) => t.replace(/https:\/\/docs\.rs\/rstsr-openblas\/[^/]+\//, 'https://docs.rs/rstsr-openblas/latest/'))),
    /latest|exact workspace version/i,
    'latest docs.rs link',
  );
  expectIssue(check(mutate(index, (t) => `${t}\nSee local-notes/run.md for details.\n`)), /scratch|workspace-local/i, 'scratch path');
  expectIssue(
    check(
      mutate(`${BOOK_EN}/serial.mdx`, (t) =>
        t.replace(
          '| `eigh.standard` | `eigh(a)`; `eigh((a, uplo))` | not implemented | none | not verified |',
          '| `eigh.standard` | `eigh(a)`; `eigh((a, uplo))` | implemented | specialized | runtime-CI |',
        ),
      ),
    ),
    /row|register|form coverage|expected|mismatch/i,
    'tampered Serial form row',
  );
  expectIssue(
    check(mutate(`${BOOK_EN}/cpu-blas.mdx`, (t) => t.replace(/## KML exception \{#kml-exception\}[\s\S]*?(?=\n## )/, '## KML exception {#kml-exception}\n\nKML behaves normally.\n'))),
    /KML|kml|exception|InvalidLayout/i,
    'removed KML exception facts',
  );
  expectIssue(
    check(
      mutate(`${BOOK_EN}/cpu-blas.mdx`, (t) =>
        t.replace(
          '| `eigvalsh.standard.stacked` | implemented | implemented | implemented | implemented | not implemented | implemented |',
          '| `eigvalsh.standard.stacked` | implemented | implemented | implemented | implemented | implemented | implemented |',
        ),
      ),
    ),
    /row|backend status|expected|mismatch/i,
    'tampered CPU status matrix',
  );
  expectIssue(
    check(mutate(`${BOOK_EN}/cuda.mdx`, (t) => t.replace(/a-Revomech/g, 'somehost'))),
    /manual|host|evidence|condition/i,
    'tampered manual host fact',
  );
});

test('summary-first API block validation rejects detailed boilerplate and incorrect gaps', () => {
  const docs = {
    eigh: 'rstsr-linalg-traits/src/docs/eigh.md',
    eigvalsh: 'rstsr-linalg-traits/src/docs/eigvalsh.md',
  };
  const wrap = (block) => `<!-- BEGIN GENERATED: device-support -->\n${block}\n<!-- END GENERATED: device-support -->`;
  const blocks = { eigh: renderApiBlock(model, 'eigh'), eigvalsh: renderApiBlock(model, 'eigvalsh') };
  assert.deepEqual(validateApiBlockText(model, 'eigh', wrap(blocks.eigh)), []);
  assert.deepEqual(validateApiBlockText(model, 'eigvalsh', wrap(blocks.eigvalsh)), []);
  const cases = [
    ['eigh', 'remove availability line', (t) => t.replace(/^Availability and verification[^\n]*$/m, ''), /availability|structure|heading/i],
    ['eigh', 'duplicate availability line', (t) => t.replace(/(^Availability and verification[^\n]*$)/m, '$1\n\n$1'), /availability|exactly once|structure/i],
    ['eigh', 're-add snapshot boilerplate', (t) => t.replace(/(^Availability and verification[^\n]*$)/m, `Snapshot: RSTSR ${model.version} (snapshot date, source commit ${model.snap.source_commit}); completeness: every form × concrete device pair; reviewed: partial.\n\n$1`), /snapshot|boilerplate|structure/i],
    ['eigh', 're-add manual evidence commit', (t) => `${t}\n\nManual run commit ${model.evidence.find((entry) => entry.type === 'manual').commit}.\n`, /manual evidence commit|commit hashes|boilerplate/i],
    ['eigh', 're-add commit hash', (t) => `${t}\n\nRun ${'f'.repeat(40)}.\n`, /commit hashes|boilerplate/i],
    ['eigh', 're-add reviewed/completeness metadata', (t) => t.replace(/(^Availability and verification[^\n]*$)/m, '$1 reviewed: partial; completeness: all.'), /reviewed|completeness|boilerplate/i],
    ['eigh', 're-add version metadata', (t) => t.replace(/(^Availability and verification[^\n]*$)/m, `$1 Snapshot version ${model.version}.`), /snapshot|version|boilerplate/i],
    ['eigh', 'unlink Serial row', (t) => t.replace(/\[Serial\]\([^)]+\)/, 'Serial'), /Device cell|row 1|expected/i],
    ['eigh', 'add Route column', (t) => t.replace('| Device | Available forms | Status | Verification |', '| Device | Available forms | Status | Route | Verification |').replace('| --- | --- | --- | --- |', '| --- | --- | --- | --- | --- |'), /header|Route/i],
    ['eigh', 'add Device class column', (t) => t.replace('| Device | Available forms | Status | Verification |', '| Device class | Available forms | Status | Verification |'), /header|Device class/i],
    ['eigh', 'add Conditions column', (t) => t.replace('| Device | Available forms | Status | Verification |', '| Device | Available forms | Status | Verification | Conditions |'), /header|Conditions/i],
    ['eigh', 'tamper Serial status', (t) => t.replace('| [Serial](https://restgroup.github.io/rstsr/docs/reference/device-support/serial) | none | not implemented | not verified |', '| [Serial](https://restgroup.github.io/rstsr/docs/reference/device-support/serial) | none | implemented | not verified |'), /Serial|row|expected/i],
    ['eigh', 'add sixth row', (t) => t.replace(/(\| \[HIP\][^\n]+)/, '$1\n| HIP | standard | implemented | runtime-CI |'), /rows|found 6|expected/i],
    ['eigh', 'remove HIP row', (t) => t.replace(/\| \[HIP\][^\n]+\n/, ''), /rows|found 4|expected/i],
    ['eigh', 'Faer implies mutable', (t) => t.replace('| standard and generalized | implemented |', '| standard, mutable and generalized | implemented |'), /Faer|imply|row|expected/i],
    ['eigh', 'CPU Device cell gains backend detail', (t) => t.replace(/\[CPU BLAS\]\(([^)]+)\)/, '[CPU BLAS (6 backends)]($1)'), /CPU BLAS|Device cell|row|expected/i],
    ['eigh', 'remove notes', (t) => t.split('\n').filter((line) => !line.startsWith('- ')).join('\n'), /four|notes|structure/i],
    ['eigh', 'add extra note', (t) => `${t}\n- Extra detail note.\n`, /four|notes|structure/i],
    ['eigh', 'eigh mentions eigvalsh', (t) => t.replace('across all public device classes', 'across all public eigh and eigvalsh device classes'), /eigvalsh|intro|structure/i],
    ['eigh', 're-add legend', (t) => `${t}\n\n**Legend.** Status and route definitions.\n`, /Legend|boilerplate|structure/i],
    ['eigh', 're-add evidence ids', (t) => `${t}\n\n- Evidence: \`source.serial\`, \`manual.cuda\`.\n`, /evidence IDs|boilerplate|four|structure/i],
    ['eigh', 're-add ledger counts', (t) => t.replace('Detailed forms and evidence:', 'Detailed forms and evidence (99 records):'), /99 records|boilerplate/i],
    ['eigh', 're-add form-key expansion', (t) => `${t}\n\n\`eigh.standard\` is mapped per device.\n`, /form-key|boilerplate|structure/i],
    ['eigh', 're-add /latest link', (t) => t.replace(model.urls.json, 'https://restgroup.github.io/rstsr/latest/data/capabilities.json'), /latest|link|intro/i],
    ['eigh', 're-add scratch path', (t) => `${t}\n\nSee local-notes/run.md.\n`, /scratch|workspace-local|structure/i],
    ['eigh', 're-add HTML table', (t) => `${t}\n\n<table><tbody><tr><td>x</td></tr></tbody></table>\n`, /HTML|Markdown-first|structure/i],
    ['eigh', 'backtick a status token', (t) => t.replace('Verification is runtime-CI.', 'Verification is `runtime-CI`.'), /plain text|status\/verification/i],
    ['eigh', 'add caption before table', (t) => t.replace('| Device | Available forms', '**Summary table.**\n\n| Device | Available forms'), /heading, availability|structure|extra/i],
    ['eigh', 'CPU note drops KML', (t) => t.replace('MKL, BLIS, AOCL, KML, and Accelerate builders', 'MKL, BLIS, AOCL, and Accelerate builders'), /KML|note|structure/i],
    ['eigh', 'CPU note drops OpenBLAS', (t) => t.replace('OpenBLAS (all forms)', 'the main backend (all forms)'), /OpenBLAS|note|structure/i],
    ['eigh', 'GPU note drops host-CI-only', (t) => t.replace('host-CI-only and compile-only CI are not runtime evidence', 'host CI is not runtime evidence'), /host-CI-only|note|structure/i],
    ['eigh', 'endpoint note loses not applicable', (t) => t.replace('eigh is not applicable (route none, verification not verified), never not implemented.', 'eigh is not implemented.'), /not applicable|note|structure/i],
    ['eigvalsh', 'Faer implies generalized', (t) => t.replace('| [Faer](https://restgroup.github.io/rstsr/docs/reference/device-support/faer) | standard 2-D and stacked |', '| [Faer](https://restgroup.github.io/rstsr/docs/reference/device-support/faer) | standard 2-D/stacked, generalized 2-D/stacked |'), /Faer|imply|expected|row/i],
    ['eigvalsh', 'Faer implies builder', (t) => t.replace('| standard 2-D and stacked | implemented |', '| standard 2-D and stacked, builder | implemented |'), /Faer|imply|expected|row/i],
    ['eigvalsh', 'CPU forms drop KML exclusion', (t) => t.replace(' (KML stacked forms excluded)', ''), /KML|excluded|row|expected/i],
    ['eigvalsh', 'KML stack facts removed', (t) => t.replace(/KML lacks stacked eigvalsh forms[^\n]*/, 'KML has special behavior.'), /KML|stacked|note|structure/i],
    ['eigvalsh', 'GPU CUDA set to implemented', (t) => t.replace('| conditional | runtime-manual |\n| [HIP]', '| implemented | runtime-manual |\n| [HIP]'), /CUDA|conditional|row|expected/i],
    ['eigvalsh', 'eigvalsh drops InvalidLayout', (t) => t.replace('InvalidLayout', 'layout refusal'), /InvalidLayout|note|structure/i],
    ['eigvalsh', 'eigvalsh drops eigvals_only', (t) => t.replace('the KML builder requires caller-set eigvals_only = true', 'the KML builder requires the caller to set the option'), /eigvals_only|caller|note|structure/i],
    ['eigvalsh', 'eigvalsh misstates KML builder as setting eigvals_only', (t) => t.replace('the KML builder requires caller-set eigvals_only = true', 'the KML builder sets eigvals_only = true'), /caller|eigvals_only|note|structure/i],
    ['eigvalsh', 'eigvalsh claims builder forms are not executed', (t) => t.replace('and Accelerate builders are compile-only', 'and Accelerate builder forms are not executed'), /not executed|compile-only|Accelerate|note|structure/i],
    ['eigvalsh', 'eigvalsh drops mutable-view restriction', (t) => t.replace('read-only/owned inputs and do not accept mutable views', 'read-only inputs'), /read-only|owned|mutable|note|structure/i],
  ];
  for (const [api, label, fn, pattern] of cases) {
    const original = blocks[api];
    const corrupt = fn(original);
    assert.notEqual(corrupt, original, `${label}: mutation no-op`);
    const files = mutate(docs[api], (text) => text.replace(original, corrupt));
    expectIssue(check(files), pattern, label);
  }
  for (const api of ['eigh', 'eigvalsh']) {
    const doc = docs[api];
    expectIssue(check(mutate(doc, (text) => text.replace('<!-- BEGIN GENERATED: device-support -->', ''))), /marker|generated/i, `${api}: begin marker removal`);
    expectIssue(check(mutate(doc, (text) => text.replace('<!-- END GENERATED: device-support -->', ''))), /marker|generated/i, `${api}: end marker removal`);
  }
});

test('facade summary validates structure, concise notes, and freshness', () => {
  const facade = renderFacadePage(model);
  const facadePath = 'rstsr/src/docs/device_support.md';
  const intro = facade.split('\n\n')[1];
  assert.deepEqual(validateFacadePageText(model, facade), []);
  expectIssue(
    check(mutate(facadePath, (t) => `${t}\nStale hand edit.\n`)),
    /stale|structure|hand-edited/i,
    'facade freshness/stale',
  );
  expectIssue(
    check(mutate(facadePath, (t) => t.replace('Feature-independent', 'Detailed'))),
    /feature-independent|intro|stale/i,
    'facade feature-independent statement',
  );
  for (const [label, fn, pattern] of [
    ['unlink eigvalsh heading', (t) => t.replace(`## [eigvalsh](${model.urls.api('eigvalsh')})`, '## eigvalsh'), /headings|API-anchor|linked/i],
    ['remove KML exclusion', (t) => t.replace(' (KML stacked forms excluded)', ''), /KML|excluded|row|expected/i],
    ['remove Faer omission wording', (t) => t.replace(/Faer implements eigh standard and generalized, and eigvalsh standard 2-D and stacked only;[^\n]*/,'Faer has support.'), /Faer|note|structure/i],
    ['remove Faer eigvalsh mutable-view restriction', (t) => t.replace('eigvalsh standard forms accept read-only/owned inputs and do not accept mutable views', 'eigvalsh standard forms accept read-only inputs'), /read-only|owned|mutable|note|structure/i],
    ['remove notes', (t) => t.split('\n').filter((line) => !line.startsWith('- ')).join('\n'), /four|notes|structure/i],
    ['add fifth note', (t) => t.replace('\n\nDetails:', '\n- Extra note.\n\nDetails:'), /four|notes|structure/i],
    ['remove eigvalsh table', (t) => t.replace(/## \[eigvalsh\][\s\S]*?(?=\n- Faer)/, `## [eigvalsh](${model.urls.api('eigvalsh')})\n\n`), /table|rows|structure/i],
    ['remove CPU row from eigvalsh table', (t) => t.replace(/\| \[CPU BLAS\]\([^\n]+KML stacked forms excluded[^\n]+\n/, ''), /rows|found 4|structure/i],
    ['remove feature-independent intro', (t) => t.replace(/Feature-independent[^\n]+/, ''), /feature-independent|intro|structure/i],
    ['duplicate intro', (t) => t.replace('## [eigh]', `${intro}\n\n## [eigh]`), /intro|structure|exactly once/i],
    ['re-add snapshot boilerplate', (t) => t.replace(intro, `Snapshot: RSTSR ${model.version} (snapshot date, source commit ${model.snap.source_commit}); completeness: every form × concrete device pair; reviewed: partial.\n\n${intro}`), /snapshot|boilerplate|structure/i],
    ['re-add reviewed/completeness metadata', (t) => t.replace(intro, `${intro} reviewed: partial; completeness: all.`), /reviewed|completeness|boilerplate|intro|structure/i],
    ['re-add version metadata', (t) => t.replace(intro, `${intro} Snapshot version ${model.version}.`), /snapshot|version|boilerplate|intro/i],
    ['remove book/JSON links', (t) => t.replace(/Details: \[Device support\][^\n]+/, ''), /link|structure|missing/i],
    ['re-add register section', (t) => `${t}\n\n## Device register\n\n| Concrete device | Crate |\n| --- | --- |\n| DeviceCpuSerial | rstsr-core |\n`, /structure|register|Concrete device|boilerplate/i],
    ['re-add manual evidence log', (t) => `${t}\n\nManual evidence: a-Revomech, MSI; --test-threads=1\n`, /manual|a-Revomech|MSI|--test-threads|boilerplate/i],
    ['re-add evidence ids', (t) => `${t}\n\nEvidence: \`source.cuda\`, \`manual.hip\`.\n`, /evidence IDs|boilerplate|structure/i],
    ['add HTML', (t) => `${t}\n\n<table><tr><td>x</td></tr></table>\n`, /HTML|plain Markdown|structure/i],
    ['use /latest API link', (t) => t.replace(model.urls.api('eigh'), 'https://docs.rs/rstsr/latest/rstsr/prelude/linalg/fn.eigh.html#device-support'), /latest|exact version|link/i],
    ['backtick status token', (t) => t.replace('Verification is runtime-manual', 'Verification is `runtime-manual`'), /plain text|status\/verification|structure/i],
  ]) {
    const corrupt = fn(facade);
    assert.notEqual(corrupt, facade, `${label}: mutation no-op`);
    const issues = validateFacadePageText(model, corrupt);
    assert.ok(issues.length > 0, `${label}: expected facade validation issues`);
    expectIssue(issues, pattern, label);
  }
  // Exact generated facade is checked against the renderer; stale content fails freshness.
  assert.equal(facade.includes('## [eigh]('), true);
  assert.equal(facade.includes('(KML stacked forms excluded)'), true);
});

test('capabilities output tampering is detected', () => {
  const caps = `${CAPABILITIES_PATH}`;
  expectIssue(
    check(mutate(caps, (t) => t.replace('"implemented": 56', '"implemented": 55'))),
    /capabilities|checksum|differs|mismatch/i,
    'tampered counts',
  );
  expectIssue(
    check(mutate(caps, (t) => t.replace('"host-CI-only"', '"host-only"'))),
    /capabilities|checksum|vocabulary|differs/i,
    'tampered vocabulary',
  );
  const parsed = JSON.parse(page(CAPABILITIES_PATH));
  parsed.checksum.value = '0'.repeat(64);
  expectIssue(check(mutate(caps, () => `${JSON.stringify(parsed, null, 2)}\n`)), /checksum|capabilities/i, 'tampered checksum');
});

test('bilingual parity catches missing anchors, row changes, and token differences', () => {
  const en = `${BOOK_EN}/index.mdx`;
  const zh = `${BOOK_ZH}/index.mdx`;
  expectIssue(check(mutate(zh, (t) => t.replace('{#device-register}', ''))), /anchor|heading|zh-hans|parity/i, 'zh anchor');
  expectIssue(
    check(mutate(zh, (t) => t.replace('(./device-support/cpu-blas#backend-register)', '(./device-support/faer#backend-register)'))),
    /row|register|token|parity|mismatch/i,
    'zh table token',
  );
  expectIssue(check(mutate(zh, () => page(en))), /locale|zh-hans|language|parity|link/i, 'English copied into zh file');
  const filesMissingZh = fresh();
  filesMissingZh.delete(`${BOOK_ZH}/serial.mdx`);
  expectIssue(check(filesMissingZh), /missing|zh-hans|locale/i, 'missing zh page');
  assert.ok(validateBilingualPages(model, built).length === 0);
});

test('validation ignores HTML in code spans and rustdoc warning blocks outside generated pages', () => {
  const serial = page(`${BOOK_EN}/serial.mdx`);
  const serialWithCode = `${serial}\nUse \`<table>\` in a Rust example or \`a < b\` in prose; both are inside code spans.\n`;
  assert.deepEqual(validateBookPageText(model, 'en', `${BOOK_EN}/serial.mdx`, serialWithCode), [], 'HTML examples inside inline code must not be flagged');
  assert.ok(serial.includes('Generated file'));
  // Authored API markdown contains rustdoc warning divs; only the marked block is validated as generated.
  const eighDoc = page('rstsr-linalg-traits/src/docs/eigh.md');
  assert.ok(eighDoc.includes('<div class="warning">'));
});

// ---------- Metadata, translations, and workflow ----------

test('book metadata checks version and zh-hans mapping', () => {
  const root = tempDir('rstsr-meta-');
  const pageText = (version) => `---\nslug: "/x"\nrstsr_meta:\n  rstsr_version: "${version}"\n---\n\n# X\n`;
  writeFiles(root, [
    ['book/docs/x.mdx', pageText(model.version)],
    ['book/i18n/zh-hans/docusaurus-plugin-content-docs/current/x.mdx', pageText(model.version)],
  ]);
  assert.deepEqual(validateBookMetadata({ rootDir: root, version: model.version }).issues, []);
  writeFiles(root, [['book/i18n/zh-hans/docusaurus-plugin-content-docs/current/x.mdx', pageText('0.0.0')]]);
  expectIssue(validateBookMetadata({ rootDir: root, version: model.version }).issues, /rstsr_version|expected/, 'wrong zh metadata version');
  fs.rmSync(path.join(root, 'book/i18n/zh-hans/docusaurus-plugin-content-docs/current/x.mdx'));
  expectIssue(validateBookMetadata({ rootDir: root, version: model.version }).issues, /missing mapped zh-hans page/, 'missing zh metadata');
  fs.rmSync(root, { recursive: true, force: true });
});

test('translation mapping covers user docs, dev docs, and canonical ADRs', () => {
  assert.equal(mapEnToZh('book/docs/reference/device-support/index.mdx'), 'book/i18n/zh-hans/docusaurus-plugin-content-docs/current/reference/device-support/index.mdx');
  assert.equal(mapEnToZh('book/dev/adr/adr-0019-capability-ledger-docs.md'), 'book/i18n/zh-hans/docusaurus-plugin-content-docs-dev/current/adr/adr-0019-capability-ledger-docs.mdx');
  assert.equal(mapEnToZh('rstsr-agents/adr/adr-0019-capability-ledger-docs.md'), 'book/i18n/zh-hans/docusaurus-plugin-content-docs-dev/current/adr/adr-0019-capability-ledger-docs.mdx');
  assert.equal(mapEnToZh('book/docs/foo.md'), 'book/i18n/zh-hans/docusaurus-plugin-content-docs/current/foo.md');
  assert.equal(mapEnToZh('rstsr/src/lib.rs'), null);
  const base = {
    rootDir: model.rootDir,
    base: 'HEAD',
    changedPaths: ['book/docs/reference/device-support/index.mdx', 'book/i18n/zh-hans/docusaurus-plugin-content-docs/current/reference/device-support/index.mdx'],
  };
  assert.deepEqual(checkTranslations(base).issues, []);
  expectIssue(
    checkTranslations({ ...base, changedPaths: ['book/docs/reference/device-support/index.mdx'] }).issues,
    /requires|same change|updated|translation/i,
    'changed EN without zh',
  );
  assert.deepEqual(
    checkTranslations({ ...base, changedPaths: ['book/i18n/zh-hans/docusaurus-plugin-content-docs/current/reference/device-support/index.mdx'] }).issues,
    [],
    'zh-only edits are allowed',
  );
  expectIssue(
    checkTranslations({ ...base, changedPaths: ['rstsr-agents/adr/adr-0019-capability-ledger-docs.md'] }).issues,
    /requires|same change|updated|adr-0019|translation/i,
    'changed canonical ADR without translation',
  );
});

test('listChangedPaths uses the provided base across multiple commits', () => {
  const root = tempDir('rstsr-git-');
  initGitRepo(root);
  writeFiles(root, [['a.txt', 'a\n']]);
  const base = commitAll(root, 'base');
  writeFiles(root, [['b.txt', 'b\n']]);
  commitAll(root, 'second');
  writeFiles(root, [['c.txt', 'c\n']]);
  commitAll(root, 'third');
  const changed = listChangedPaths({ rootDir: root, base });
  assert.deepEqual(changed, ['b.txt', 'c.txt']);
  fs.rmSync(root, { recursive: true, force: true });
});

test('workflow translation base handles push before-commit, PR base, and safe fallback', () => {
  const wfPath = path.join(model.rootDir, '.github/workflows/book-pages.yml');
  const wf = fs.readFileSync(wfPath, 'utf8');
  const stepStart = wf.indexOf('- name: Check changed user-facing pages are translated');
  assert.ok(stepStart > 0);
  const scriptStart = wf.indexOf('run: |', stepStart);
  assert.ok(scriptStart > 0);
  const scriptEnd = wf.indexOf('\n      - name: Build website', scriptStart);
  assert.ok(scriptEnd > 0);
  const scriptIndented = wf.slice(scriptStart + 'run: |\n'.length, scriptEnd);
  const script = scriptIndented
    .split('\n')
    .map((line) => (line.startsWith('          ') ? line.slice(10) : line))
    .join('\n');
  const root = tempDir('rstsr-wf-');
  initGitRepo(root);
  writeFiles(root, [['a.txt', 'a\n']]);
  const base = commitAll(root, 'base');
  writeFiles(root, [['b.txt', 'b\n']]);
  const second = commitAll(root, 'second');
  writeFiles(root, [['c.txt', 'c\n']]);
  const head = commitAll(root, 'third');
  const bin = path.join(root, '.test-bin');
  const argsFile = path.join(root, '.test-args');
  fs.mkdirSync(bin, { recursive: true });
  fs.writeFileSync(path.join(bin, 'npm'), `#!/bin/sh\nprintf '%s\\n' "$@" > ${JSON.stringify(argsFile)}\n`, { mode: 0o755 });
  const run = (env) => {
    if (fs.existsSync(argsFile)) fs.rmSync(argsFile);
    const result = spawnSync('bash', ['-c', script], {
      cwd: root,
      encoding: 'utf8',
      env: { ...process.env, PATH: `${bin}:${process.env.PATH}`, EVENT_NAME: 'push', PUSH_BEFORE: '', PR_BASE: '', ...env },
    });
    assert.equal(result.status, 0, result.stderr);
    return fs.readFileSync(argsFile, 'utf8').trim().split('\n');
  };
  assert.deepEqual(run({ EVENT_NAME: 'push', PUSH_BEFORE: base }), ['run', 'docs:translations', '--', '--base', base]);
  assert.deepEqual(run({ EVENT_NAME: 'pull_request', PUSH_BEFORE: second, PR_BASE: base }), ['run', 'docs:translations', '--', '--base', base]);
  assert.deepEqual(run({ EVENT_NAME: 'workflow_dispatch', PUSH_BEFORE: base, PR_BASE: second }), ['run', 'docs:translations', '--', '--base', second]);
  assert.deepEqual(run({ EVENT_NAME: 'pull_request', PUSH_BEFORE: second, PR_BASE: '' }), ['run', 'docs:translations', '--', '--base', second]);
  assert.deepEqual(run({ EVENT_NAME: 'pull_request', PUSH_BEFORE: second, PR_BASE: 'deadbeef' }), ['run', 'docs:translations', '--', '--base', second]);
  assert.deepEqual(run({ EVENT_NAME: 'push', PUSH_BEFORE: '0'.repeat(40) }), ['run', 'docs:translations', '--', '--base', second]);
  assert.deepEqual(run({ EVENT_NAME: 'push', PUSH_BEFORE: '' }), ['run', 'docs:translations', '--', '--base', second]);
  assert.deepEqual(run({ EVENT_NAME: 'push', PUSH_BEFORE: 'deadbeef' }), ['run', 'docs:translations', '--', '--base', second]);
  assert.notEqual(head, second);
  assert.ok(wf.includes("if: github.event_name == 'push' && github.ref == 'refs/heads/main'"));
  const deploy = wf.slice(wf.indexOf('\n  deploy:'));
  assert.ok(deploy.includes("if: github.event_name == 'push' && github.ref == 'refs/heads/main'"));
  assert.ok(wf.includes('npm run docs:check') && wf.includes('npm run docs:test'));
  assert.equal(wf.includes('github.event.pull_request.base.sha'), true);
  assert.equal(wf.includes('github.event.before'), true);
  fs.rmSync(root, { recursive: true, force: true });
  assert.equal(execFileSync('which', ['bash'], { encoding: 'utf8' }).trim().length > 0, true);
});

test('workflow wiring rejects unsafe translation-base scripts and missing evidence path filters', () => {
  const read = (rel) => fs.readFileSync(path.join(model.rootDir, rel), 'utf8');
  const wf = read('.github/workflows/book-pages.yml');
  assert.deepEqual(bookWorkflowTranslationBaseIssues(wf), []);
  const mutations = [
    ['remove event switch', (t) => t.replace('case "$EVENT_NAME" in', 'if true; then'), /switch explicitly on EVENT_NAME/i],
    ['PR uses push before', (t) => t.replace('BASE_SHA="$PR_BASE"', 'BASE_SHA="$PUSH_BEFORE"'), /pull_request translation diff base must use the PR base/i],
    ['push uses PR base', (t) => t.replace('BASE_SHA="$PUSH_BEFORE"', 'BASE_SHA="$PR_BASE"'), /push translation diff base must use PUSH_BEFORE/i],
    ['dispatch falls back to PR base', (t) => t.replace('*)\n              BASE_SHA="$(git rev-parse --verify HEAD^ 2>/dev/null || git rev-parse HEAD)"', '*)\n              BASE_SHA="$PR_BASE"'), /workflow_dispatch and other events must fall back explicitly to HEAD\^/i],
    ['remove validation fallback', (t) => t.replace(/          if \[ -z "\$BASE_SHA" \][\s\S]*?          fi\n/, ''), /validate the selected commit and fall back to HEAD\^/i],
    ['inline cross-event fallback', (t) => t.replace('PR_BASE: ${{ github.event.pull_request.base.sha }}', "PR_BASE: ${{ github.event.pull_request.base.sha || 'HEAD^' }}"), /inline-fallback across events|PR_BASE/i],
  ];
  for (const [label, fn, pattern] of mutations) {
    const mutated = fn(wf);
    assert.notEqual(mutated, wf, `${label}: mutation is a no-op`);
    expectIssue(bookWorkflowTranslationBaseIssues(mutated), pattern, `${label} (helper)`);
  }

  const root = tempDir('rstsr-wiring-');
  const baseFiles = [
    ['book/package.json', read('book/package.json')],
    ['book/docusaurus.config.js', read('book/docusaurus.config.js')],
    ['.github/workflows/book-pages.yml', wf],
    ['.github/workflows/tier1-linalg-traits.yml', read('.github/workflows/tier1-linalg-traits.yml')],
  ];
  writeFiles(root, baseFiles);
  assert.deepEqual(validateWiring({ rootDir: root, version: model.version }), []);
  for (const [label, fn, pattern] of mutations) {
    writeFiles(root, [['.github/workflows/book-pages.yml', fn(wf)]]);
    expectIssue(validateWiring({ rootDir: root, version: model.version }), pattern, `${label} (validateWiring)`);
  }

  const evidenceInputs = [...new Set(model.evidence.flatMap((ev) => [...(ev.paths ?? []), ...(ev.workflow ? [ev.workflow] : [])]))].sort();
  assert.deepEqual(bookWorkflowPathIssues(wf, evidenceInputs), []);
  const withoutTests = wf.replaceAll('      - "crates-device/*/tests/**"\n', '');
  assert.notEqual(withoutTests, wf);
  expectIssue(bookWorkflowPathIssues(withoutTests, evidenceInputs), /push path filter missing "crates-device\/\*\/tests\/\*\*"|does not cover evidence input crates-device/i, 'missing evidence path filter');
  const onlyPushDropped = wf.replace('      - "crates-device/*/tests/**"\n', '');
  assert.notEqual(onlyPushDropped, wf);
  expectIssue(bookWorkflowPathIssues(onlyPushDropped, evidenceInputs), /push and pull_request path filters must match/i, 'push/PR path filter divergence');
  expectIssue(bookWorkflowPathIssues(wf, ['rstsr-unknown/src/lib.rs']), /does not cover evidence input rstsr-unknown\/src\/lib\.rs/i, 'uncovered evidence input');
  const missingWorkflow = wf.replace('      - ".github/workflows/tier2-accelerate.yml"\n', '');
  assert.notEqual(missingWorkflow, wf);
  expectIssue(bookWorkflowPathIssues(missingWorkflow, evidenceInputs), /missing "\.github\/workflows\/tier2-accelerate\.yml"/i, 'missing evidence workflow filter');
  writeFiles(root, [['.github/workflows/book-pages.yml', withoutTests]]);
  expectIssue(validateWiring({ rootDir: root, version: model.version }), /crates-device\/\*\/tests\/\*\*|does not cover evidence input/i, 'validateWiring path filter mutation');
  fs.rmSync(root, { recursive: true, force: true });
});

test('runtime-CI evidence commands must be cargo test executions', () => {
  assert.equal(runtimeCiCommandIssue('RSTSR_DEV=1 cargo test -p rstsr-openblas --release -- --test-threads=1'), null);
  assert.equal(runtimeCiCommandIssue('env FOO=bar cargo test -p rstsr-accelerate --release --features linalg -- --test-threads=1'), null);
  assert.equal(runtimeCiCommandIssue('RUSTFLAGS="-C target-cpu=native" cargo +nightly test -p rstsr'), null);
  for (const bad of [
    'cargo clippy --workspace --all-targets -- -D warnings',
    'cargo build --release',
    'cargo test -p rstsr --no-run',
    'cargo test -p rstsr -- --test-threads=1 && cargo clippy --workspace',
    'python rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_validation_f64.py',
  ]) {
    assert.ok(runtimeCiCommandIssue(bad), `${bad}: should be rejected`);
  }

  // The workflow still contains cargo test elsewhere, but the cited CI command itself must execute tests.
  const tier1Openblas = fs.readFileSync(path.join(model.rootDir, '.github/workflows/tier1-openblas.yml'), 'utf8');
  const nonTest = 'python rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_validation_f64.py';
  assert.ok(tier1Openblas.includes(nonTest) && tier1Openblas.includes('cargo test'));
  const replaced = buildModel();
  replaced.evidenceMap.get('ci.openblas').commands = [nonTest];
  expectIssue(validateLedger(replaced), /cargo test execution/i, 'non-test runtime-CI command in workflow containing cargo test');

  // Clippy commands are never runtime evidence even when they are copied verbatim from clippy.yml.
  const clippy = buildModel();
  const clippyEvidence = clippy.evidenceMap.get('ci.clippy');
  clippyEvidence.verification = 'runtime-CI';
  expectIssue(validateLedger(clippy), /cargo test execution/i, 'clippy command rejected as runtime-CI evidence');
});

test('authored book pages pin exact RSTSR docs.rs links and Cargo snippet versions', () => {
  const pageText = (extra) => `---\nslug: "/x"\nrstsr_meta:\n  rstsr_version: "${model.version}"\n---\n\n# X\n\n${extra}\n`;
  const validExtra = [
    'See [rstsr](https://docs.rs/rstsr/0.11.0-alpha.1/rstsr/) and [DeviceOpenBLAS](https://docs.rs/rstsr-openblas/0.11.0-alpha.1/rstsr_openblas/struct.DeviceOpenBLAS.html).',
    'External references: [num](https://docs.rs/num/latest/num/), [SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.eigh.html), and [NumPy](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html).',
    '```toml\nrstsr = { version = "0.11.0-alpha.1", features = ["linalg", "faer"] }\nrstsr-openblas = { version = "0.11.0-alpha.1", default-features = false, features = ["linalg"] }\n```',
  ].join('\n\n');
  assert.deepEqual(authoredPageVersionIssues('book/docs/x.mdx', validExtra, model.version), []);
  assert.deepEqual(rstsrDocsLinkIssues('x', 'https://docs.rs/num/latest/num/ https://numpy.org/doc/stable/ https://docs.scipy.org/doc/scipy/', model.version), []);
  assert.deepEqual(cargoSnippetVersionIssues('x', '```toml\nrstsr = { version = "0.11.0-alpha.1" }\n```', model.version), []);

  const root = tempDir('rstsr-authored-');
  const writePair = (enExtra) => writeFiles(root, [
    ['book/docs/x.mdx', pageText(enExtra)],
    ['book/i18n/zh-hans/docusaurus-plugin-content-docs/current/x.mdx', pageText(validExtra)],
  ]);
  writePair(validExtra);
  assert.deepEqual(validateBookMetadata({ rootDir: root, version: model.version }).issues, []);

  const validMeta = (extra) => extra;
  for (const [label, badExtra, pattern] of [
    ['unpinned RSTSR docs.rs link', validMeta(validExtra.replace('https://docs.rs/rstsr-openblas/0.11.0-alpha.1/rstsr_openblas/struct.DeviceOpenBLAS.html', 'https://docs.rs/rstsr-openblas')), /RSTSR docs\.rs link must pin exact workspace version/i],
    ['latest RSTSR docs.rs link', 'See [rstsr](https://docs.rs/rstsr/latest/rstsr/).', /RSTSR docs\.rs link for rstsr uses version latest/i],
    ['stale RSTSR docs.rs version', 'See [rstsr](https://docs.rs/rstsr/0.10.0/rstsr/).', /expected exact workspace version/i],
    ['stale inline Cargo version', '```toml\nrstsr = { version = "0.10.0" }\n```', /Cargo snippet for rstsr uses version "0\.10\.0"/i],
    ['stale simple Cargo version', '```toml\nrstsr-openblas = "0.10.0"\n```', /Cargo snippet for rstsr-openblas uses version "0\.10\.0"/i],
    ['unversioned Cargo snippet', '```toml\nrstsr = { features = ["linalg"] }\n```', /must pin workspace version/i],
  ]) {
    writePair(badExtra);
    expectIssue(validateBookMetadata({ rootDir: root, version: model.version }).issues, pattern, label);
  }
  // External reference URLs are not RSTSR docs.rs links and must not be flagged.
  writePair('External only: [num](https://docs.rs/num/latest/num/), [SciPy](https://docs.scipy.org/doc/scipy/), [NumPy](https://numpy.org/doc/stable/).');
  assert.deepEqual(validateBookMetadata({ rootDir: root, version: model.version }).issues, []);
  // Authored dev pages are checked too.
  writePair(validExtra);
  writeFiles(root, [['book/dev/dev-guide.mdx', '# Dev\n\nSee https://docs.rs/rstsr-openblas .\n']]);
  expectIssue(validateBookMetadata({ rootDir: root, version: model.version }).issues, /book\/dev\/dev-guide\.mdx: RSTSR docs\.rs link must pin exact workspace version/i, 'authored dev page link');
  fs.rmSync(root, { recursive: true, force: true });
});

test('root readme is scanned for exact RSTSR docs.rs links and stale versions fail docs:check', () => {
  const read = (rel) => fs.readFileSync(path.join(model.rootDir, rel), 'utf8');
  const validReadme = read('readme.md');
  assert.ok(validReadme.includes(`https://docs.rs/rstsr/${model.version}/rstsr/`));
  assert.ok(validReadme.includes('https://docs.rs/rstsr/badge.svg'));
  assert.deepEqual(rstsrDocsLinkIssues('readme.md', validReadme, model.version), []);
  // Badge assets are ignored, while unpinned documentation links are rejected.
  assert.deepEqual(rstsrDocsLinkIssues('x', 'https://docs.rs/rstsr/badge.svg', model.version), []);
  expectIssue(rstsrDocsLinkIssues('x', 'https://docs.rs/rstsr', model.version), /must pin exact workspace version/i, 'unpinned root-readme style link');

  const root = tempDir('rstsr-root-readme-');
  const pageText = `---\nslug: "/x"\nrstsr_meta:\n  rstsr_version: "${model.version}"\n---\n\n# X\n\nSee [rstsr](https://docs.rs/rstsr/${model.version}/rstsr/).\n`;
  writeFiles(root, [
    ['readme.md', validReadme],
    ['book/docs/x.mdx', pageText],
    ['book/i18n/zh-hans/docusaurus-plugin-content-docs/current/x.mdx', pageText],
    ['book/package.json', read('book/package.json')],
    ['book/docusaurus.config.js', read('book/docusaurus.config.js')],
    ['.github/workflows/book-pages.yml', read('.github/workflows/book-pages.yml')],
    ['.github/workflows/tier1-linalg-traits.yml', read('.github/workflows/tier1-linalg-traits.yml')],
  ]);
  assert.deepEqual(validateBookMetadata({ rootDir: root, version: model.version }).issues, []);
  assert.deepEqual(validateAllOffline({ model, files: built, repoRoot: root }), []);

  // Stale root-readme RSTSR docs.rs version must fail the offline docs:check path.
  const staleReadme = validReadme.replace(`https://docs.rs/rstsr/${model.version}/rstsr/`, 'https://docs.rs/rstsr/0.10.0/rstsr/');
  assert.notEqual(staleReadme, validReadme);
  writeFiles(root, [['readme.md', staleReadme]]);
  expectIssue(
    validateAllOffline({ model, files: built, repoRoot: root }),
    /readme\.md: RSTSR docs\.rs link for rstsr uses version 0\.10\.0, expected exact workspace version/i,
    'stale root readme version must fail docs:check',
  );
  expectIssue(
    validateBookMetadata({ rootDir: root, version: model.version }).issues,
    /readme\.md: RSTSR docs\.rs link for rstsr uses version 0\.10\.0, expected exact workspace version/i,
    'stale root readme version in metadata check',
  );
  fs.rmSync(root, { recursive: true, force: true });
});
