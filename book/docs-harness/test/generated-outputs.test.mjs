import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import {
  EVIDENCE_LEVELS,
  VERIFICATION_ORDER,
  allFormIds,
  buildModel,
  classFormSummary,
  cpuDeviceIds,
  evidenceIdsForRecords,
  kml2dForms,
  kmlGapForms,
  oneRecord,
  recordsFor,
} from '../render/ledger.mjs';
import { buildOutputs, CAPABILITIES_PATH } from '../render/outputs.mjs';
import { verifyCapabilitiesText, CHECKSUM_TARGET } from '../render/capabilities.mjs';
import {
  authoredDriverScopeIssues,
  markdownHtmlIssues,
  parseMarkdownHeadings,
  parseMarkdownTables,
  validateFacadePageText,
  validateGeneratedOutputs,
} from '../render/validate.mjs';
import { renderApiBlock } from '../render/api-block.mjs';
import { renderFacadePage } from '../render/facade-page.mjs';
import {
  summaryApiIntro,
  summaryApiNotes,
  summaryFacadeIntro,
  summaryFacadeNotes,
  summaryRows,
  summaryTableHeaders,
} from '../render/summary.mjs';
import { validateSchema } from './helpers.mjs';

const BOOK_EN = 'book/docs/reference/device-support';
const BOOK_ZH = 'book/i18n/zh-hans/docusaurus-plugin-content-docs/current/reference/device-support';
const API_PATHS = {
  eigh: 'rstsr-linalg-traits/src/docs/eigh.md',
  eigvalsh: 'rstsr-linalg-traits/src/docs/eigvalsh.md',
};
const FACADE_PATH = 'rstsr/src/docs/device_support.md';

const model = buildModel();
const { files: built } = buildOutputs(model);
const content = (rel) => built.get(rel)?.content;
const generatedFiles = () => buildOutputs(model).files;
const formsForApiIdsForTest = (api) => model.forms.filter((form) => form.api === api).map((form) => form.id);
const section = (text, anchor) => {
  const lines = text.split(/\r?\n/);
  const headings = parseMarkdownHeadings(text);
  const h = headings.find((x) => x.anchor === anchor);
  assert.ok(h, `missing section #${anchor}`);
  let end = lines.length;
  for (const next of headings) {
    if (next.line > h.line && next.level <= h.level) {
      end = next.line - 1;
      break;
    }
  }
  return lines.slice(h.line - 1, end).join('\n');
};
const tableInSection = (text, anchor) => {
  const tables = parseMarkdownTables(section(text, anchor));
  assert.equal(tables.length, 1, `expected exactly one table in #${anchor}`);
  return tables[0];
};

test('generation is deterministic and disk outputs are fresh', () => {
  const first = generatedFiles();
  const second = generatedFiles();
  assert.equal(first.size, 20);
  assert.deepEqual([...first.keys()].sort(), [...second.keys()].sort());
  for (const [rel, entry] of first) {
    assert.equal(entry.content, second.get(rel).content, `${rel} must be deterministic`);
  }
  const capsA = first.get(CAPABILITIES_PATH).content;
  const capsB = second.get(CAPABILITIES_PATH).content;
  assert.equal(capsA, capsB);
  assert.equal(verifyCapabilitiesText(capsA).issues.length, 0);
  for (const [rel, entry] of first) {
    const disk = fs.readFileSync(path.join(model.rootDir, rel), 'utf8');
    assert.equal(disk, entry.content, `${rel} on disk is stale; run npm run docs:generate`);
  }
});

test('capabilities.json conforms to the checked-in schema and closed vocabularies', () => {
  const schema = JSON.parse(fs.readFileSync(path.join(model.rootDir, 'book/docs-harness/schema.json'), 'utf8'));
  const caps = JSON.parse(content(CAPABILITIES_PATH));
  assert.deepEqual(validateSchema(schema, caps), []);
  assert.equal(caps.version, model.version);
  assert.equal(caps.snapshot.date, model.snap.date);
  assert.equal(caps.snapshot.source_commit, model.snap.source_commit);
  assert.equal(caps.records.length, 99);
  assert.equal(caps.devices.length, 11);
  assert.equal(caps.forms.length, 9);
  const formOverrides = caps.forms.filter((f) => f.device_call_forms);
  assert.deepEqual(formOverrides.map((f) => f.id).sort(), ['eigh.standard', 'eigvalsh.standard.2d', 'eigvalsh.standard.stacked']);
  for (const form of formOverrides) {
    assert.deepEqual(Object.keys(form.device_call_forms), ['DeviceFaer']);
    const calls = form.device_call_forms.DeviceFaer;
    assert.equal(calls.length, 4);
    assert.ok(calls.some((c) => c.includes('(a, None)')));
    assert.ok(calls.some((c) => c.includes('(a, Some(uplo))')));
  }
  for (const form of caps.forms.filter((f) => !f.device_call_forms)) {
    assert.equal('device_call_forms' in form, false, `${form.id}: generic forms must not carry device overrides`);
  }
  assert.equal(caps.public_classes.length, 5);
  assert.equal(caps.evidence.length, 35);
  assert.deepEqual(caps.closed_vocabularies.verification, VERIFICATION_ORDER);
  assert.deepEqual(caps.closed_vocabularies.verification, [
    'runtime-CI',
    'runtime-manual',
    'host-CI-only',
    'compile-only',
    'not verified',
  ]);
  assert.deepEqual(Object.keys(caps.legends.verification), VERIFICATION_ORDER);
  assert.deepEqual(EVIDENCE_LEVELS, ['runtime-CI', 'host-CI-only', 'compile-only']);
  assert.equal(schema.$defs.verification.enum.length, 5);
  assert.ok(schema.$defs.verification.enum.includes('host-CI-only'));
  assert.equal(caps.counts.by_api.eigh, 44);
  assert.equal(caps.counts.by_api.eigvalsh, 55);
  assert.equal(caps.counts.by_status.implemented, 56);
  assert.equal(caps.counts.by_status.conditional, 18);
  assert.equal(caps.counts.by_status['not implemented'], 16);
  assert.equal(caps.counts.by_status['not applicable'], 9);
  assert.equal(caps.counts.by_route.specialized, 68);
  assert.equal(caps.counts.by_route.composed, 1);
  assert.equal(caps.counts.by_route['fallback chain'], 5);
  assert.equal(caps.counts.by_route.none, 25);
  assert.equal(caps.counts.by_verification['runtime-CI'], 20);
  assert.equal(caps.counts.by_verification['runtime-manual'], 18);
  assert.equal(caps.counts.by_verification['compile-only'], 36);
  assert.equal(caps.counts.by_verification['not verified'], 25);
  assert.equal(caps.counts.by_verification['host-CI-only'], undefined);
  assert.equal('null' in caps.counts.by_class, false);
  assert.deepEqual(caps.counts.by_class, {
    Serial: 9,
    Faer: 9,
    'CPU BLAS': 54,
    CUDA: 9,
    HIP: 9,
  });
  assert.deepEqual(caps.counts.by_role, { compute: 90, transfer: 9 });
  assert.equal(caps.counts.transfer_endpoint_records, 9);
  for (const device of model.devices) assert.equal(caps.counts.by_device[device.id], 9);
  assert.equal(caps.checksum.target, CHECKSUM_TARGET);
  assert.equal(caps.urls.book, 'https://restgroup.github.io/rstsr/docs/reference/device-support');
  assert.equal(caps.urls.machine_json, 'https://restgroup.github.io/rstsr/data/capabilities.json');
  assert.equal(caps.urls.cpu_blas_detail, 'https://restgroup.github.io/rstsr/docs/reference/device-support/cpu-blas');
  for (const device of caps.devices) {
    if (device.role === 'compute') assert.ok(device.book_url.startsWith('https://restgroup.github.io/rstsr/docs/reference/device-support/'));
    assert.ok(device.docs_url.startsWith('https://docs.rs/'));
    assert.ok(device.docs_url.includes(`/${model.version}/`));
  }
  const transfer = caps.records.filter((r) => r.device === 'DeviceCudaPinned');
  assert.equal(transfer.length, 9);
  assert.ok(transfer.every((r) => r.status === 'not applicable' && r.route === 'none' && r.verification === 'not verified' && r.device_class === null));
  const kmlBuilder = caps.records.find((r) => r.id === 'eigvalsh.builder@DeviceKML');
  assert.ok(kmlBuilder.behavior.includes('kml_builder_no_eigenvectors'));
  assert.equal(kmlBuilder.behavior.includes('kml_discard_eigenvectors'), false);
  const kml2dTuple = caps.records.filter((r) => r.device === 'DeviceKML' && kml2dForms(model).includes(r.form));
  assert.equal(kml2dTuple.length, 2);
  assert.ok(kml2dTuple.every((r) => r.behavior.includes('kml_discard_eigenvectors')));
  assert.equal(caps.records.find((r) => r.id === 'eigvalsh.standard.2d@DeviceKML').route_detail, 'cpu.kml-eigvalsh-standard');
  assert.equal(caps.records.find((r) => r.id === 'eigvalsh.generalized.2d@DeviceKML').route_detail, 'cpu.kml-eigvalsh-generalized');
  assert.equal(caps.snapshot.source_commit, '00977b772352b7e84723e7b5bdafba80ab0966c6');
  for (const manual of caps.evidence.filter((entry) => entry.type === 'manual')) {
    assert.equal(manual.commit, '78c4c3115bfd9fa350a9b7b2fc81af32306278b6');
  }
  for (const record of caps.records.filter((r) => r.device === 'DeviceAccelerate')) {
    assert.ok(record.conditions.some((c) => c.kind === 'platform' && c.value === 'macos-15-arm64'));
    if (record.form.endsWith('.builder')) {
      assert.equal(record.verification, 'compile-only');
      assert.ok(record.conditions.some((c) => c.kind === 'evidence-context' && c.value === 'accelerate-builder'));
    } else {
      assert.equal(record.verification, 'runtime-CI');
      assert.ok(record.conditions.some((c) => c.kind === 'runtime-trigger' && c.value === 'accelerate'));
    }
  }
  for (const locale of ['en', 'zh-hans']) {
    const t = model.t[locale];
    for (const key of ['platform.macos-15-arm64', 'runtime-trigger.accelerate', 'evidence-context.accelerate-builder']) {
      const text = t(`condition_values.${key}`);
      assert.ok(text.includes('DeviceAccelerate'), `${locale} ${key} must be scoped to DeviceAccelerate`);
      assert.equal(/(?:does not execute builder|builder forms? (?:are|is) not executed|不执行构建器)/i.test(text), false, `${locale} ${key} must not claim builders are unexecuted`);
    }
    assert.ok(t('condition_values.evidence-context.accelerate-builder').includes('no successful builder solve') || t('condition_values.evidence-context.accelerate-builder').includes('没有成功的构建器求解'));
    assert.ok(t('facts.accelerate_trigger').includes('DeviceAccelerate') && t('facts.accelerate_trigger').includes('ci:full'));
    assert.equal(/(?:does not execute builder|builder forms? (?:are|is) not executed)/i.test(t('facts.accelerate_trigger')), false);
  }
});

test('generated book pages are Markdown-first MDX with no HTML table trees or JSX', () => {
  const allPages = [
    `${BOOK_EN}/index.mdx`,
    ...model.classes.map((cls) => `${BOOK_EN}/${cls.page_slug}.mdx`),
    `${BOOK_ZH}/index.mdx`,
    ...model.classes.map((cls) => `${BOOK_ZH}/${cls.page_slug}.mdx`),
  ];
  for (const rel of allPages) {
    const text = content(rel);
    assert.ok(text, `missing ${rel}`);
    assert.deepEqual(markdownHtmlIssues(rel, text), [], rel);
    for (const forbidden of ['<table', '<thead', '<tbody', '<tr', '<td', '<th', '<caption', '<div', '<Link', 'useBaseUrl', 'className=', 'data-table=', 'data-backend=', 'data-legend=', 'import ', 'https://restgroup.github.io/rstsr/latest', '/latest/']) {
      assert.equal(text.includes(forbidden), false, `${rel} must not contain ${forbidden}`);
    }
    assert.ok(text.startsWith('---\nslug: "/reference/device-support'), `${rel} front matter`);
    assert.ok(text.includes(':::warning\n'), `${rel} warning admonition`);
    assert.ok(text.includes('{#snapshot-and-scope}') || text.includes('{#device-register}') || text.includes('{#backend-register}'), `${rel} anchors`);
    assert.ok(text.includes('pathname:///data/capabilities.json'), `${rel} static JSON pathname link`);
    assert.equal(text.includes('./index'), false, `${rel} must not use ./index`);
    const links = [...text.matchAll(/\]\(([^)\s]+)\)/g)].map((m) => m[1]);
    for (const target of links) {
      assert.ok(
        target === 'pathname:///data/capabilities.json' || target.startsWith('#') || target.startsWith('./') || target.startsWith('../') || target.startsWith('https://docs.rs/'),
        `${rel}: unexpected link target ${target}`,
      );
      assert.equal(target.includes('/latest'), false);
    }
    for (const target of links.filter((l) => l.startsWith('https://docs.rs/'))) {
      assert.ok(target.includes(`/${model.version}/`), `${rel}: docs.rs link must use exact version: ${target}`);
    }
    const tables = parseMarkdownTables(text);
    assert.ok(tables.length > 0);
    const lines = text.split(/\r?\n/);
    for (const table of tables) {
      let i = table.line - 2;
      while (i >= 0 && !lines[i].trim()) i -= 1;
      assert.match(lines[i], /^\*\*.+\*\*$/, `${rel}: table at line ${table.line} needs a plain-text caption paragraph`);
    }
  }
  for (const [rel, text] of [
    [BOOK_EN, content(`${BOOK_EN}/index.mdx`)],
    [BOOK_ZH, content(`${BOOK_ZH}/index.mdx`)],
  ]) {
    assert.ok(text.includes('[`DeviceCpuSerial`](./device-support/serial#device-register)'));
  }
  const index = content(`${BOOK_EN}/index.mdx`);
  for (const target of ['serial', 'faer', 'cpu-blas', 'cuda', 'hip']) {
    assert.ok(index.includes(`./device-support/${target}`), `index must link ./device-support/${target}`);
  }
  const cpu = content(`${BOOK_EN}/cpu-blas.mdx`);
  assert.ok(cpu.includes('../device-support'), 'class pages link back to the index as ../device-support');
  assert.ok(cpu.includes('[capabilities.json](pathname:///data/capabilities.json)'));
  assert.ok(index.includes('./device-support/cpu-blas#kml-exception'), 'index gap links keep the detail anchor relative to the index route');
});

test('book index facts: register, function index, transfer endpoint, gaps, completeness', () => {
  const index = content(`${BOOK_EN}/index.mdx`);
  const headings = parseMarkdownHeadings(index);
  assert.deepEqual(
    headings.filter((h) => h.level === 2).map((h) => h.anchor),
    ['snapshot-and-scope', 'device-register', 'transfer-endpoint', 'function-device-index', 'known-gaps', 'completeness'],
  );
  assert.ok(headings.some((h) => h.anchor === 'register-notes'));
  const register = tableInSection(index, 'device-register');
  assert.deepEqual(register.headers.map((h) => h.replace(/`/g, '')), ['Concrete device', 'Device class', 'Crate', 'Feature(s)', 'Runtime', 'Docs']);
  assert.equal(register.rows.length, 11);
  assert.deepEqual(
    register.rows.map((r) => r[0].replace(/\[|\]|`|\(.*\)/g, '')),
    model.devices.map((d) => d.id),
  );
  assert.ok(register.rows[0][0].includes('(./device-support/serial#device-register)'));
  assert.ok(register.rows[2][0].includes('(./device-support/cpu-blas#backend-register)'));
  assert.ok(register.rows[10][0].includes('(#transfer-endpoint)'));
  assert.equal(register.rows[10][1], '[Transfer endpoint](#transfer-endpoint)');
  for (const row of register.rows) {
    assert.ok(row[5].includes(`https://docs.rs/`));
    assert.ok(row[5].includes(`/${model.version}/`));
  }
  const fn = tableInSection(index, 'function-device-index');
  assert.deepEqual(fn.headers[0], 'Function');
  assert.equal(fn.rows.length, 2);
  assert.ok(fn.rows[0][0].includes('`eigh` / `eigh_f`'));
  assert.ok(fn.rows[1][0].includes('`eigvalsh` / `eigvalsh_f`'));
  for (let i = 0; i < model.classes.length; i += 1) {
    assert.ok(fn.headers[i + 1].includes(`(./device-support/${model.classes[i].page_slug})`));
  }
  const gaps = section(index, 'known-gaps');
  for (const probe of ['DeviceCudaPinned', 'DeviceKML', 'InvalidLayout', './device-support/cpu-blas', 'no runtime CI covers MKL', 'compile-only', 'runtime-manual']) {
    assert.ok(gaps.toLowerCase().includes(probe.toLowerCase()), `gaps missing ${probe}`);
  }
  assert.ok(section(index, 'completeness').includes('99 records'));
  assert.ok(index.includes('reviewed: partial'));
  assert.ok(index.includes(model.snap.source_commit));
  assert.ok(index.includes(model.urls.deviceDocs(model.deviceMap.get('DeviceCudaPinned'))));
});

test('class pages: forms, conditions, evidence, and KML/manual nuances', () => {
  for (const cls of model.classes) {
    const text = content(`${BOOK_EN}/${cls.page_slug}.mdx`);
    const tables = parseMarkdownTables(text);
    assert.equal(tables.length, cls.label === 'CPU BLAS' ? 4 : 2, `${cls.label} table count`);
    const forms = tableInSection(text, 'form-coverage');
    assert.deepEqual(forms.rows.map((r) => r[0].replaceAll('`', '')), allFormIds(model));
    for (const record of recordsFor(model, { className: cls.label })) {
      const row = forms.rows.find((r) => r[0] === `\`${record.form}\``);
      assert.ok(row, `${cls.label} missing form row ${record.form}`);
      if (cls.label !== 'CPU BLAS') {
        assert.deepEqual(row.slice(2), [record.status, record.route, record.verification]);
      } else {
        const form = model.formMap.get(record.form);
        assert.equal(row[2], classFormSummary(model, form.api, record.form, 'CPU BLAS').route);
      }
    }
    const evidence = section(text, 'evidence');
    const ids = evidenceIdsForRecords(model, recordsFor(model, { className: cls.label }));
    for (const id of ids) assert.ok(evidence.includes(`- \`${id}\` — `), `${cls.label} evidence missing ${id}`);
    const coverage = section(text, 'evidence-coverage');
    for (const formId of allFormIds(model)) assert.ok(coverage.includes(`- \`${formId}\` — `));
    assert.ok(section(text, 'conditions').includes('**Form conditions and behaviors**'));
    assert.ok(text.includes('pathname:///data/capabilities.json'));
  }
  const serial = content(`${BOOK_EN}/serial.mdx`);
  assert.ok(serial.includes('EighAPI'));
  assert.ok(serial.includes('EigvalshAPI'));
  const serialForms = tableInSection(serial, 'form-coverage');
  assert.ok(serialForms.rows.every((r) => r.slice(2).join('|') === 'not implemented|none|not verified'));

  const faer = content(`${BOOK_EN}/faer.mdx`);
  for (const call of [
    '`eigh((a, None))`',
    '`eigh((a, Some(uplo)))`',
    '`eigvalsh((a, None))`',
    '`eigvalsh((a, Some(uplo)))`',
  ]) {
    assert.ok(faer.includes(call), `Faer page missing optional-triangle call form ${call}`);
  }
  assert.ok(faer.includes(model.t.en('behaviors.faer_standard_overloads')));
  for (const slug of ['serial', 'cpu-blas', 'cuda', 'hip']) {
    assert.equal(content(`${BOOK_EN}/${slug}.mdx`).includes('Some(uplo)'), false, `${slug}: Faer overloads must stay on the Faer page`);
  }

  const cpu = content(`${BOOK_EN}/cpu-blas.mdx`);
  const status = tableInSection(cpu, 'backend-status');
  assert.deepEqual(status.headers.slice(1), ['OpenBLAS', 'MKL', 'BLIS', 'AOCL', 'KML', 'Accelerate']);
  assert.equal(status.rows.length, 9);
  const verification = tableInSection(cpu, 'backend-verification');
  assert.deepEqual(verification.headers.slice(1), ['OpenBLAS', 'MKL', 'BLIS', 'AOCL', 'KML', 'Accelerate']);
  const openblasIdx = cpuDeviceIds(model).indexOf('DeviceOpenBLAS');
  assert.ok(verification.rows.every((r) => r[openblasIdx + 1] === 'runtime-CI'));
  for (const r of status.rows) {
    const formId = r[0].replaceAll('`', '');
    cpuDeviceIds(model).forEach((deviceId, index) => {
      assert.equal(r[index + 1], oneRecord(model, formId, deviceId).status, `status matrix ${formId}@${deviceId}`);
      assert.equal(verification.rows.find((x) => x[0] === r[0])[index + 1], oneRecord(model, formId, deviceId).verification, `verification matrix ${formId}@${deviceId}`);
    });
  }
  const kml = section(cpu, 'kml-exception');
  for (const formId of kmlGapForms(model)) assert.ok(kml.includes(`\`${formId}\``));
  for (const formId of kml2dForms(model)) assert.ok(kml.includes(`\`${formId}\``));
  assert.ok(kml.includes('InvalidLayout'));
  assert.ok(kml.includes('eigvals_only = true'));
  assert.ok(kml.includes('the caller must set `eigvals_only = true`'));
  assert.ok(kml.includes('the builder does not set it'));
  assert.ok(kml.includes('refused with `InvalidValue`'));
  assert.ok(kml.includes('computes eigenvalues only'));
  assert.equal(kml.includes('builder sets `eigvals_only`'), false);
  assert.ok(cpu.includes(model.t.en('route_details.cpu.kml-eigvalsh-standard')));
  assert.ok(cpu.includes(model.t.en('route_details.cpu.kml-eigvalsh-generalized')));
  assert.ok(cpu.includes('?SYEVD') && cpu.includes('?SYGVD'));
  assert.ok(cpu.includes('DeviceAccelerate'));
  assert.ok(cpu.includes('no successful builder solve'));
  assert.equal(/builder forms are not executed|does not execute builder forms/i.test(cpu), false);
  const conditions = section(cpu, 'conditions');
  const blocks = new Map();
  let current = null;
  for (const line of conditions.split(/\r?\n/)) {
    const match = line.match(/^- `([^`]+)` — /);
    if (match) {
      current = match[1];
      blocks.set(current, []);
    } else if (current && /^  - /.test(line)) blocks.get(current).push(line.slice(4));
  }
  const discard = model.t.en('behaviors.kml_discard_eigenvectors');
  const builder = model.t.en('behaviors.kml_builder_no_eigenvectors');
  const stacked = model.t.en('reasons.kml_stacked_refused');
  for (const formId of allFormIds(model)) {
    const block = (blocks.get(formId) ?? []).join('\n');
    assert.equal(block.includes(discard), kml2dForms(model).includes(formId), `${formId} discard behavior scope`);
    assert.equal(block.includes(builder), formId === 'eigvalsh.builder', `${formId} builder behavior scope`);
    assert.equal(block.includes(stacked), kmlGapForms(model).includes(formId), `${formId} stacked refusal scope`);
  }

  const cuda = content(`${BOOK_EN}/cuda.mdx`);
  const hip = content(`${BOOK_EN}/hip.mdx`);
  const manualCommit = '78c4c3115bfd9fa350a9b7b2fc81af32306278b6';
  for (const [text, manualId] of [[cuda, 'manual.cuda'], [hip, 'manual.hip']]) {
    assert.ok(text.includes(manualCommit), `${manualId}: full manual run commit missing`);
    assert.ok(text.includes(`commit ${model.snap.source_commit.slice(0, 8)}`), `${manualId}: snapshot short commit missing`);
  }
  for (const [text, probe] of [
    [cuda, ['a-Revomech', 'NVIDIA GeForce RTX 5070 Laptop GPU', '595.112.07', 'CUDARC_CUDA_VERSION=13040', 'test_linalg_entries']],
    [hip, ['MSI', 'AMD Radeon RX 9070 (gfx1201)', 'HIP 7.17.26434', 'LD_LIBRARY_PATH=/opt/rocm/lib', 'test_eigh_manifest']],
  ]) {
    const evidence = section(text, 'evidence');
    for (const token of probe) assert.ok(evidence.includes(token), `manual evidence missing ${token}`);
    assert.ok(evidence.includes('--test-threads=1'));
    assert.ok(evidence.includes('`manual.cuda`') || evidence.includes('`manual.hip`'));
  }
  const cudaEvidence = section(cuda, 'evidence');
  assert.ok(cudaEvidence.includes('`manual.cuda`'));
  assert.ok(cudaEvidence.includes('7 passed') || cudaEvidence.includes('entry tests: 7'));
  const hipEvidence = section(hip, 'evidence');
  assert.ok(hipEvidence.includes('`manual.hip`'));
  assert.ok(hipEvidence.includes('`test_eigh_manifest`'));
  const cudaForms = tableInSection(cuda, 'form-coverage');
  assert.ok(cudaForms.rows.every((r) => r[2] === 'conditional' && r[4] === 'runtime-manual'));
  const hipForms = tableInSection(hip, 'form-coverage');
  assert.ok(hipForms.rows.every((r) => r[2] === 'conditional' && r[4] === 'runtime-manual'));
});

test('API blocks are concise five-row summary tables with links and short notes', () => {
  for (const api of ['eigh', 'eigvalsh']) {
    const text = content(API_PATHS[api]);
    const block = renderApiBlock(model, api);
    assert.ok(text.includes(block), `${api}: checked-in block differs from renderer`);
    assert.ok(block.length <= 3000, `${api}: summary block should stay concise (${block.length} chars)`);
    const headings = parseMarkdownHeadings(block);
    assert.deepEqual(headings.map((h) => [h.level, h.title]), [[1, 'Device support']]);
    const intro = block.split('\n\n')[1];
    assert.equal(intro, summaryApiIntro(model, api));
    assert.ok(intro.startsWith('Availability and verification across all public device classes.'));
    assert.ok(intro.includes('Detailed forms and evidence:'));
    assert.ok(intro.includes(`[Device support](${model.urls.book('/reference/device-support')})`));
    assert.ok(intro.includes(`[capabilities.json](${model.urls.json})`));
    for (const forbidden of ['Snapshot:', 'snapshot', 'reviewed', 'completeness', 'source commit', model.version, model.snap.date, model.snap.source_commit]) {
      assert.equal(block.includes(forbidden), false, `${api}: summary must not carry snapshot/provenance boilerplate (${forbidden})`);
    }
    const tables = parseMarkdownTables(block);
    assert.equal(tables.length, 1, `${api}: exactly one summary table`);
    const table = tables[0];
    assert.deepEqual(table.headers, ['Device', 'Available forms', 'Status', 'Verification']);
    assert.deepEqual(table.headers, summaryTableHeaders(model.t.en));
    assert.equal(table.headers.some((h) => /Route|Form key|Device class|Conditions/.test(h)), false);
    assert.equal(table.rows.length, 5);
    assert.deepEqual(
      table.rows.map((r) => r[0].match(/^\[([^\]]+)\]/)[1]),
      ['Serial', 'Faer', 'CPU BLAS', 'CUDA', 'HIP'],
    );
    for (let i = 0; i < model.classes.length; i += 1) {
      const cls = model.classes[i];
      assert.equal(table.rows[i][0], `[${cls.label}](${model.urls.book(`/reference/device-support/${cls.page_slug}`)})`);
    }
    assert.equal(table.rows[2][0], `[CPU BLAS](${model.urls.book('/reference/device-support/cpu-blas')})`);
    for (const row of table.rows) {
      assert.equal(row.length, 4);
      assert.equal(row[1].includes('`'), false);
      assert.equal(row[2].includes('`'), false);
      assert.equal(row[3].includes('`'), false);
    }
    const rows = Object.fromEntries(summaryRows(model, api).map((r) => [r.className, r]));
    assert.deepEqual([rows.Serial.availableForms, rows.Serial.status, rows.Serial.verification], [[], 'not implemented', 'not verified']);
    assert.equal(table.rows[0][1], 'none');
    assert.equal(table.rows[0][2], 'not implemented');
    assert.equal(table.rows[0][3], 'not verified');
    assert.equal(rows.Faer.status, 'implemented');
    assert.equal(rows.Faer.verification, 'runtime-CI');
    assert.equal(rows['CPU BLAS'].status, 'implemented');
    assert.equal(rows['CPU BLAS'].verification, 'runtime-CI');
    for (const gpu of ['CUDA', 'HIP']) {
      assert.equal(rows[gpu].status, 'conditional');
      assert.equal(rows[gpu].verification, 'runtime-manual');
      assert.deepEqual(rows[gpu].availableForms, formsForApiIdsForTest(api));
    }
    assert.equal(table.rows[2][2], 'implemented');
    assert.equal(table.rows[2][3], 'runtime-CI');
    assert.equal(table.rows[3][2], 'conditional');
    assert.equal(table.rows[3][3], 'runtime-manual');
    assert.equal(table.rows[4][2], 'conditional');
    assert.equal(table.rows[4][3], 'runtime-manual');

    const notes = block.split(/\r?\n/).filter((line) => line.startsWith('- ')).map((line) => line.slice(2));
    assert.equal(notes.length, 4, `${api}: at most four short notes`);
    assert.deepEqual(notes, summaryApiNotes(model, api));
    for (const note of notes) assert.ok(note.length <= 520, `${api}: note too long (${note.length})`);
    const [faerNote, cpuNote, gpuNote, endpointNote] = notes;
    assert.ok(faerNote.includes('not implemented') && faerNote.includes('runtime-CI'));
    assert.ok(faerNote.includes('builder'));
    assert.ok(cpuNote.includes('runtime-CI') && cpuNote.includes('OpenBLAS') && cpuNote.includes('Accelerate') && cpuNote.includes('compile-only'));
    assert.ok(cpuNote.includes('](' + model.urls.book('/reference/device-support/cpu-blas') + ')'));
    assert.ok(gpuNote.includes('cuSOLVER') && gpuNote.includes('hipSOLVER') && gpuNote.includes('2-D') && gpuNote.includes('evd/gvd'));
    assert.ok(gpuNote.includes('runtime-manual') && gpuNote.includes('host-CI-only') && gpuNote.includes('compile-only'));
    assert.ok(endpointNote.includes('DeviceCudaPinned') && endpointNote.includes('DeviceHipPinned') && endpointNote.includes('not applicable'));
    assert.ok(endpointNote.includes('never not implemented'));

    for (const forbidden of [
      'Device class',
      'Form key',
      '| Route |',
      '**Legend.**',
      '**Status legend**',
      '**Route legend**',
      '**Verification legend**',
      '**Evidence and review**',
      '**Conditions:**',
      '**Evidence:**',
      'Evidence register',
      '99 records',
      'a-Revomech',
      'MSI',
      '--test-threads=1',
      'test_linalg_entries',
      'manual.cuda',
      'manual.hip',
      ...model.evidence.filter((entry) => entry.type === 'manual').map((entry) => entry.commit),
      'eigh.standard',
      'eigh.builder',
      'eigvalsh.standard.stacked',
      'eigvalsh.builder',
    ]) {
      assert.equal(block.includes(forbidden), false, `${api}: summary must not carry detailed boilerplate ${forbidden}`);
    }
    assert.equal(/`(?:implemented|conditional|not implemented|not applicable|runtime-CI|runtime-manual|host-CI-only|compile-only|not verified)`/.test(block), false);
    for (const manual of model.evidence.filter((entry) => entry.type === 'manual')) {
      assert.equal(block.includes(manual.commit), false, `${api}: summary must not carry manual evidence commit`);
      assert.equal(block.includes(manual.commit.slice(0, 8)), false, `${api}: summary must not carry manual commit prefix`);
    }
    assert.equal(/\b[0-9a-f]{40}\b/.test(block), false, `${api}: summary must not carry a 40-hex commit hash`);
    assert.deepEqual(authoredDriverScopeIssues(API_PATHS[api], text), []);
    assert.deepEqual(markdownHtmlIssues(API_PATHS[api], block), []);
    assert.equal(block.includes('/latest'), false);

    if (api === 'eigh') {
      assert.equal(/\beigvalsh\b/.test(block), false);
      assert.equal(block.includes('read-only'), false);
      assert.equal(block.includes('owned'), false);
      assert.equal(block.includes('mutable views'), false);
      assert.equal(table.rows[1][1], 'standard and generalized');
      assert.equal(table.rows[2][1], 'standard, mutable, generalized, and builder');
      assert.equal(table.rows[3][1], 'standard, mutable, generalized, and builder');
      assert.equal(table.rows[4][1], 'standard, mutable, generalized, and builder');
      assert.ok(faerNote.includes('mutable'));
      assert.equal(cpuNote.includes('InvalidLayout'), false);
      assert.equal(cpuNote.includes('eigvals_only'), false);
      assert.equal(cpuNote.includes('stacked'), false);
    } else {
      assert.ok(block.includes('stacked'));
      assert.equal(table.rows[1][1], 'standard 2-D and stacked');
      assert.equal(table.rows[1][1].includes('generalized'), false);
      assert.equal(table.rows[1][1].includes('mutable'), false);
      assert.equal(table.rows[1][1].includes('builder'), false);
      assert.ok(/KML/.test(table.rows[2][1]) && /excluded/.test(table.rows[2][1]));
      assert.ok(table.rows[2][1].includes('stacked') && table.rows[2][1].includes('builder'));
      assert.equal(table.rows[3][1], 'standard 2-D/stacked, generalized 2-D/stacked, and builder');
      assert.equal(table.rows[4][1], 'standard 2-D/stacked, generalized 2-D/stacked, and builder');
      for (const token of ['KML', 'stacked', 'not implemented', 'not verified', 'InvalidLayout', 'eigvals_only', 'discard']) {
        assert.ok(cpuNote.includes(token), `eigvalsh CPU note missing ${token}`);
      }
      assert.ok(faerNote.includes('generalized'));
      assert.ok(faerNote.includes('builder'));
      assert.ok(faerNote.includes('read-only/owned inputs and do not accept mutable views'));
    }
  }
  for (const [doc, api] of [[content(API_PATHS.eigh), 'eigh'], [content(API_PATHS.eigvalsh), 'eigvalsh']]) {
    const begin = doc.indexOf('<!-- BEGIN GENERATED: device-support -->');
    const end = doc.indexOf('<!-- END GENERATED: device-support -->');
    const overloads = doc.indexOf('\n# Overloads Table');
    assert.ok(begin > 0 && end > begin && overloads > end, `${api}: block placement must precede Overloads Table`);
    assert.ok(doc.slice(0, begin).toLowerCase().includes('row/column major notice'), `${api}: block must follow the order notice`);
    assert.ok(doc.slice(begin, end).includes(renderApiBlock(model, api)));
    assert.equal(doc.includes('/latest'), false);
  }
});

test('facade page is a concise feature-independent summary with freshness', () => {
  const facade = content(FACADE_PATH);
  assert.equal(facade, renderFacadePage(model));
  assert.deepEqual(validateFacadePageText(model, facade), []);
  assert.ok(facade.length <= 5200, `facade summary should stay concise (${facade.length} chars)`);
  const headings = parseMarkdownHeadings(facade);
  assert.deepEqual(
    headings.map((h) => [h.level, h.title]),
    [
      [1, 'Device support'],
      [2, `[eigh](${model.urls.api('eigh')})`],
      [2, `[eigvalsh](${model.urls.api('eigvalsh')})`],
    ],
  );
  assert.ok(model.urls.api('eigh').includes(`/${model.version}/`));
  assert.ok(model.urls.api('eigh').endsWith('#device-support'));
  const intro = facade.split('\n\n')[1];
  assert.equal(intro, summaryFacadeIntro(model));
  assert.ok(intro.includes('Feature-independent'));
  assert.ok(intro.includes('regardless of the docs.rs feature set'));
  assert.ok(intro.includes('all five public device classes'));
  for (const forbidden of ['Snapshot:', 'snapshot', 'reviewed', 'completeness', 'source commit', model.snap.date, model.snap.source_commit]) {
    assert.equal(facade.includes(forbidden), false, `facade summary must not carry snapshot/provenance boilerplate (${forbidden})`);
  }
  const facadeWithoutApiLinks = facade.replace(/\]\(https:\/\/docs\.rs\/[^)]+\)/g, ']()');
  assert.equal(facadeWithoutApiLinks.includes(model.version), false, 'facade version appears only in exact-version API anchor links');
  const tables = parseMarkdownTables(facade);
  assert.equal(tables.length, 2);
  for (const [index, api] of [[0, 'eigh'], [1, 'eigvalsh']]) {
    assert.deepEqual(tables[index].headers, ['Device', 'Available forms', 'Status', 'Verification']);
    assert.deepEqual(tables[index].headers, summaryTableHeaders(model.t.en));
    assert.equal(tables[index].rows.length, 5);
    const expectedRows = summaryRows(model, api).map((row) => [`[${row.label}](${row.detailUrl})`, row.formsLabel, row.status, row.verification]);
    assert.deepEqual(tables[index].rows, expectedRows);
  }
  assert.ok(tables[1].rows[1][1].includes('standard 2-D and stacked'));
  assert.equal(tables[1].rows[1][1].includes('generalized'), false);
  assert.ok(tables[1].rows[2][1].includes('KML stacked forms excluded'));
  const notes = facade.split(/\r?\n/).filter((line) => line.startsWith('- ')).map((line) => line.slice(2));
  assert.equal(notes.length, 4);
  assert.deepEqual(notes, summaryFacadeNotes(model));
  for (const note of notes) assert.ok(note.length <= 520, `facade note too long (${note.length})`);
  assert.ok(notes[0].includes('eigh mutable') && notes[0].includes('eigvalsh generalized') && notes[0].includes('builders are not implemented'));
  assert.ok(notes[0].includes('eigvalsh standard forms accept read-only/owned inputs and do not accept mutable views'));
  assert.ok(notes[1].includes('KML implements all eigh forms') && notes[1].includes('lacks stacked eigvalsh forms'));
  assert.ok(notes[1].includes('InvalidLayout') && notes[1].includes('eigvals_only'));
  assert.ok(notes[2].includes('cuSOLVER') && notes[2].includes('hipSOLVER') && notes[2].includes('runtime-manual'));
  assert.ok(notes[3].includes('eigh and eigvalsh') && notes[3].includes('not applicable'));
  assert.ok(facade.includes(`Details: [Device support](${model.urls.book('/reference/device-support')}); machine-readable facts: [capabilities.json](${model.urls.json}).`));
  for (const forbidden of [
    'Device register',
    'Concrete device',
    'Function and device index',
    'Known gaps',
    'Manual evidence',
    'Evidence summary',
    'Review and data',
    'Evidence register',
    'Source references',
    '99 records',
    '35 entries',
    'a-Revomech',
    'MSI',
    '--test-threads=1',
    'test_linalg_entries',
    'test_eigh_manifest',
    'manual.cuda',
    'manual.hip',
    ...model.evidence.filter((entry) => entry.type === 'manual').map((entry) => entry.commit),
    'source.serial',
    'ci.tier',
    '**Legend.**',
    '**Status legend**',
    '**Route legend**',
    '**Verification legend**',
    'eigh.standard',
    'eigvalsh.builder',
  ]) {
    assert.equal(facade.includes(forbidden), false, `facade summary must not carry detailed boilerplate ${forbidden}`);
  }
  for (const target of [...facade.matchAll(/\]\(([^)]+)\)/g)].map((m) => m[1])) {
    assert.ok(target.startsWith('https://'), `facade link must be absolute: ${target}`);
    assert.equal(target.includes('/latest'), false);
  }
  assert.equal(/\b[0-9a-f]{40}\b/.test(facade), false, 'facade summary must not carry commit hashes');
  for (const manual of model.evidence.filter((entry) => entry.type === 'manual')) {
    assert.equal(facade.includes(manual.commit), false, 'facade must not carry manual evidence commits');
  }
  for (const api of ['eigh', 'eigvalsh']) {
    assert.deepEqual(authoredDriverScopeIssues(API_PATHS[api], content(API_PATHS[api])), []);
  }
  assert.deepEqual(markdownHtmlIssues(FACADE_PATH, facade), []);
  assert.ok(facade.includes(`](${model.urls.book('/reference/device-support')})`));
  assert.ok(facade.includes(`](${model.urls.json})`));
  assert.ok(facade.includes(`](${model.urls.book('/reference/device-support/cpu-blas')})`));

  // Facade staleness and structural tampering are caught (freshness tests).
  assert.ok(validateGeneratedOutputs(model, new Map([[FACADE_PATH, { content: `${facade}\nstale\n`, kind: 'facade' }]])).some((i) => /stale/.test(i)));
  for (const [label, mutate, pattern] of [
    ['remove KML exclusion', (t) => t.replace(' (KML stacked forms excluded)', ''), /KML|excluded|row|mismatch/i],
    ['unlink API heading', (t) => t.replace(`## [eigh](${model.urls.api('eigh')})`, '## eigh'), /API-anchor|linked|headings/i],
    ['re-add register section', (t) => `${t}\n\n## Device register\n\n| Concrete device | Crate |\n| --- | --- |\n| DeviceCpuSerial | rstsr-core |\n`, /structure|register|Concrete device|boilerplate/i],
    ['duplicate intro', (t) => t.replace('## [eigvalsh]', `${intro}\n\n## [eigvalsh]`), /structure|intro|exactly once/i],
    ['re-add snapshot boilerplate', (t) => t.replace(intro, `Snapshot: RSTSR ${model.version} (snapshot date, source commit ${model.snap.source_commit}); completeness: every form × concrete device pair; reviewed: partial.\n\n${intro}`), /snapshot|boilerplate|structure/i],
    ['re-add manual commit', (t) => t.replace('\n\nDetails:', `\n\nManual run commit ${model.evidence.find((entry) => entry.type === 'manual').commit}.\n\nDetails:`), /manual evidence commit|commit hashes|boilerplate/i],
    ['re-add commit hash', (t) => t.replace('\n\nDetails:', `\n\nRun ${'a'.repeat(40)}.\n\nDetails:`), /commit hashes|boilerplate/i],
    ['misstate KML builder as setting eigvals_only', (t) => t.replace('KML builder requires caller-set eigvals_only = true', 'KML builder sets eigvals_only = true'), /caller|eigvals_only|note/i],
    ['claim builder forms are not executed', (t) => t.replace('and Accelerate builders are compile-only', 'and Accelerate builder forms are not executed'), /not executed|compile-only|note/i],
    ['re-add reviewed/completeness metadata', (t) => t.replace(intro, `${intro} reviewed: partial; completeness: all.`), /reviewed|completeness|boilerplate|structure/i],
    ['remove table', (t) => t.replace(/## \[eigvalsh\][\s\S]*?(?=\n- Faer)/, '## [eigvalsh]\n\n'), /table|structure|row/i],
    ['add extra note', (t) => t.replace('\n\nDetails:', '\n- Extra note.\n\nDetails:'), /four|note|structure/i],
    ['add stale host log', (t) => t.replace('--test-threads=1', '--test-threads=1'), /--test-threads=1/],
  ]) {
    const corrupt = mutate(facade);
    if (label === 'add stale host log') {
      const withHost = `${facade}\n\nHost: a-Revomech; command --test-threads=1\n`;
      assert.ok(validateFacadePageText(model, withHost).length > 0);
      continue;
    }
    assert.notEqual(corrupt, facade, `${label}: mutation no-op`);
    assert.ok(validateFacadePageText(model, corrupt).some((i) => pattern.test(i)), `${label}: expected issue matching ${pattern}`);
  }
});

test('all generated outputs pass the offline validator', () => {
  assert.deepEqual(validateGeneratedOutputs(model, built), []);
});

test('expected manual evidence ids are present in capabilities and facade', () => {
  const caps = JSON.parse(content(CAPABILITIES_PATH));
  const manualIds = caps.evidence.filter((e) => e.type === 'manual').map((e) => e.id);
  assert.deepEqual(manualIds, ['manual.cuda', 'manual.hip']);
  assert.equal(caps.evidence.length, 35);
  assert.deepEqual(
    ['source', 'test', 'ci', 'manual'].map((type) => caps.evidence.filter((e) => e.type === type).length),
    [13, 9, 11, 2],
  );
  assert.equal(caps.evidence.find((e) => e.id === 'manual.cuda').date, model.snap.date);
  assert.equal(caps.evidence.find((e) => e.id === 'manual.hip').outcome.eigh_manifest.passed, 2);
});
