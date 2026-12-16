// Offline validation for the ledger, repository metadata, generated views,
// and their wiring. No network access and no wall-clock time.

import fs from 'node:fs';
import path from 'node:path';
import {
  EVIDENCE_LEVELS,
  EVIDENCE_TYPE_ORDER,
  ROUTE_ORDER,
  STATUS_ORDER,
  VERIFICATION_ORDER,
  allFormIds,
  callFormsForDevice,
  classFormSummary,
  cpuDeviceIds,
  evidenceIdsForRecords,
  faerGapForms,
  formsForApi,
  formsForApiIds,
  functionDeviceStatuses,
  indexPath,
  kml2dForms,
  kmlGapForms,
  oneRecord,
  recordsFor,
} from './ledger.mjs';
import { checkLocaleParity, uniqueInOrder } from './common.mjs';
import { CHECKSUM_TARGET, verifyCapabilitiesText } from './capabilities.mjs';
import { renderFacadePage } from './facade-page.mjs';
import {
  summaryApiIntro,
  summaryApiNotes,
  summaryFacadeHeadingMd,
  summaryFacadeIntro,
  summaryFacadeNotes,
  summaryLinks,
  summaryRows,
  summaryTableHeaders,
  summaryTableMd,
} from './summary.mjs';
import { API_DOC_PATHS, CAPABILITIES_PATH, FACADE_DOC_PATH } from './outputs.mjs';

const ALLOWED_EVIDENCE_KINDS = new Set([
  'surface',
  'absence',
  'implementation',
  'runtime-refusal',
  'transfer-endpoint',
]);
const ALLOWED_GAP_KINDS = new Set(['absent', 'runtime-refusal', 'transfer-endpoint']);
const ALLOWED_DTYPES = new Set(['f32', 'f64', 'c32', 'c64']);
const ALLOWED_LIFECYCLE = new Set(['active', 'deprecated', 'removed']);
const SHAPE_BY_FORM = {
  'eigh.standard': '2d-stacked',
  'eigh.standard.mutable': '2d-stacked',
  'eigh.generalized': '2d-stacked',
  'eigh.builder': '2d-builder',
  'eigvalsh.standard.2d': '2d',
  'eigvalsh.standard.stacked': 'stacked',
  'eigvalsh.generalized.2d': '2d',
  'eigvalsh.generalized.stacked': 'stacked',
  'eigvalsh.builder': '2d-builder',
};
const SCRATCH_PATTERNS = [
  /\/home\//,
  /\/Users\//,
  /\/tmp\//,
  /local-notes/,
  /local-runs/,
  /local-tmp/,
  /rstsr-improve-trajectory/,
  /rstsr-wt-/,
  /file:\/\//,
  /(^|[^.\w])\.\.\//,
];
const ALLOWED_ABSOLUTE_PREFIXES = ['/opt/rocm/lib'];

function collectStrings(value, out = []) {
  if (typeof value === 'string') out.push(value);
  else if (Array.isArray(value)) for (const v of value) collectStrings(v, out);
  else if (value && typeof value === 'object') for (const v of Object.values(value)) collectStrings(v, out);
  return out;
}

export function scratchPathIssues(label, text) {
  const issues = [];
  for (const pattern of SCRATCH_PATTERNS) {
    const match = text.match(pattern);
    if (match) {
      const cleaned = ALLOWED_ABSOLUTE_PREFIXES.reduce((acc, prefix) => acc.replaceAll(prefix, ''), text);
      const retry = cleaned.match(pattern);
      if (retry) issues.push(`${label}: contains workspace-local or scratch path pattern ${pattern}`);
    }
  }
  return issues;
}

export function latestLinkIssues(label, text) {
  const issues = [];
  if (/\/latest(?:\/|["'\s)#]|$)/.test(text)) issues.push(`${label}: contains a /latest link or path`);
  const docsLinks = [...text.matchAll(/https:\/\/docs\.rs\/([^/\s)"'<>]+)\/([^/\s)"'<>#]+)/g)];
  return { issues, docsLinks };
}

export function exactDocsVersionIssues(label, text, version) {
  const { issues, docsLinks } = latestLinkIssues(label, text);
  for (const match of docsLinks) {
    if (match[2] !== version) {
      issues.push(`${label}: docs.rs link uses version ${match[2]}, expected exact workspace version ${version} (${match[0]})`);
    }
  }
  return issues;
}

// Closed verification vocabulary rule: a record's runtime-level verification
// must be backed by CI evidence recorded at the matching level. `host-CI-only`
// is a valid record verification for host-side-only forms and must not be
// silently rejected; it requires matching host-CI-only evidence.
export function verificationCiIssue(verification, ciLevels) {
  if (verification === 'runtime-CI' && !ciLevels.includes('runtime-CI')) {
    return 'runtime-CI records must reference a runtime-CI CI evidence entry';
  }
  if (verification === 'compile-only' && !ciLevels.includes('compile-only')) {
    return 'compile-only records must reference a compile-only CI evidence entry';
  }
  if (verification === 'host-CI-only' && !ciLevels.includes('host-CI-only')) {
    return 'host-CI-only records must reference a host-CI-only CI evidence entry';
  }
  return null;
}

function stripShellEnvPrefix(command) {
  let rest = String(command).trim();
  const assignment = /^(?:[A-Za-z_][A-Za-z0-9_]*=(?:"[^"]*"|'[^']*'|\S+))\s+/;
  let match = rest.match(assignment);
  while (match) {
    rest = rest.slice(match[0].length);
    match = rest.match(assignment);
  }
  if (/^env(?:\s|$)/.test(rest)) {
    rest = rest.slice(3).trimStart();
    match = rest.match(assignment);
    while (match) {
      rest = rest.slice(match[0].length);
      match = rest.match(assignment);
    }
  }
  return rest;
}

// Positive runtime-CI command rule: an evidence command must itself invoke
// `cargo test` (leading environment assignments are allowed). Finding
// `cargo test` elsewhere in the workflow does not make a clippy/build command
// runtime evidence.
export function runtimeCiCommandIssue(command) {
  const rest = stripShellEnvPrefix(command);
  if (!/^(?:\S*\/)?cargo(?:\s+\+[A-Za-z0-9_.+-]+)?\s+test(?:\s|$)/.test(rest)) {
    return `runtime-CI command must be a cargo test execution: ${command}`;
  }
  if (/(?:^|\s)--no-run(?:\s|$)/.test(rest)) {
    return `runtime-CI command must not use --no-run: ${command}`;
  }
  if (/(?:&&|\|\||;|\|)/.test(rest)) {
    return `runtime-CI command must be a single cargo test execution: ${command}`;
  }
  return null;
}

// ---------- Ledger validation ----------

export function validateLedger(model) {
  const issues = [];
  const t = model.t.en;
  const tZh = model.t['zh-hans'];
  const add = (msg) => issues.push(msg);

  // Locale structure and evidence coverage.
  issues.push(...checkLocaleParity(model.localeData.en, model.localeData['zh-hans']));
  for (const [locale, tr] of [
    ['en', t],
    ['zh-hans', tZh],
  ]) {
    for (const cls of model.classes) {
      if (!tr.has(`classes.${cls.label}.summary`) || !tr.has(`classes.${cls.label}.intro`)) {
        add(`locale ${locale}: missing class strings for ${cls.label}`);
      }
    }
    for (const ev of model.evidence) {
      if (!tr.has(`evidence.${ev.id}.title`) || !tr.has(`evidence.${ev.id}.scope`)) {
        add(`locale ${locale}: missing evidence title/scope for ${ev.id}`);
      }
    }
  }

  // Snapshot and schema.
  for (const [name, data] of [
    ['snapshot.json', model.snapshot],
    ['devices.json', model.devicesData],
    ['eigh.json', model.ledger],
  ]) {
    if (data.schema_version !== '1.0.0') add(`${name}: schema_version must be "1.0.0", found ${JSON.stringify(data.schema_version)}`);
  }
  if (model.snapshot.snapshot.date && !/^\d{4}-\d{2}-\d{2}$/.test(model.snapshot.snapshot.date)) {
    add('snapshot.date must be YYYY-MM-DD');
  }
  if (!/^[0-9a-f]{40}$/.test(model.snapshot.snapshot.source_commit ?? '')) {
    add('snapshot.source_commit must be a full 40-character git commit');
  }
  if (model.scope.api_family !== 'eigh') add(`snapshot.scope.api_family must be "eigh"`);
  if (model.scope.version_source !== 'Cargo.toml [workspace.package].version') {
    add('snapshot.scope.version_source must name Cargo.toml [workspace.package].version');
  }
  if (model.scope.docs_base !== 'https://docs.rs') add('snapshot.scope.docs_base must be https://docs.rs');
  if (model.scope.site_base !== 'https://restgroup.github.io/rstsr') {
    add('snapshot.scope.site_base must be https://restgroup.github.io/rstsr');
  }
  if (model.scope.book_base !== 'https://restgroup.github.io/rstsr/docs') {
    add('snapshot.scope.book_base must be https://restgroup.github.io/rstsr/docs');
  }
  if (!/^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$/.test(model.version)) add(`workspace version ${model.version} is not a supported prerelease/release version`);

  // Forms.
  const expectedFormIds = allFormIds(model);
  if (new Set(expectedFormIds).size !== expectedFormIds.length) add('duplicate form ids in eigh.json');
  if (JSON.stringify(model.scope.forms) !== JSON.stringify(expectedFormIds)) {
    add('snapshot.scope.forms must list the eigh.json form ids in the same order');
  }
  for (const api of ['eigh', 'eigvalsh']) {
    const forms = formsForApiIds(model, api);
    const expectedCount = api === 'eigh' ? 4 : 5;
    if (forms.length !== expectedCount) add(`${api}: expected ${expectedCount} forms, found ${forms.length}`);
  }
  for (const form of model.forms) {
    if (!['eigh', 'eigvalsh'].includes(form.api)) add(`form ${form.id}: unknown api ${form.api}`);
    if (!form.id.startsWith(`${form.api}.`)) add(`form ${form.id}: id does not start with api prefix`);
    if (!Array.isArray(form.call_forms) || form.call_forms.length === 0) add(`form ${form.id}: call_forms must be non-empty`);
    if (form.device_call_forms !== undefined) {
      if (!form.device_call_forms || typeof form.device_call_forms !== 'object' || Array.isArray(form.device_call_forms)) {
        add(`form ${form.id}: device_call_forms must map device ids to call-form arrays`);
      } else {
        for (const [deviceId, calls] of Object.entries(form.device_call_forms)) {
          if (!model.deviceMap.has(deviceId)) add(`form ${form.id}: device_call_forms has unknown device ${deviceId}`);
          if (!Array.isArray(calls) || calls.length === 0 || calls.some((call) => typeof call !== 'string')) {
            add(`form ${form.id}: device_call_forms.${deviceId} must be a non-empty array of strings`);
          }
        }
      }
    }
    if (!t.has(`forms.${form.id}.label`)) add(`locale en: missing forms.${form.id}.label`);
    if (!tZh.has(`forms.${form.id}.label`)) add(`locale zh-hans: missing forms.${form.id}.label`);
  }

  // Classes, devices, aliases.
  const classLabels = model.classes.map((c) => c.label);
  if (JSON.stringify(model.scope.public_classes) !== JSON.stringify(classLabels)) {
    add('snapshot.scope.public_classes must match devices.json public class labels');
  }
  if (JSON.stringify(model.scope.concrete_devices) !== JSON.stringify(model.devices.map((d) => d.id))) {
    add('snapshot.scope.concrete_devices must match devices.json device ids in order');
  }
  if (new Set(model.devices.map((d) => d.id)).size !== model.devices.length) add('duplicate concrete device ids');
  const deviceIds = new Set(model.devices.map((d) => d.id));
  const classDeviceIds = new Set(model.classes.flatMap((c) => c.device_ids));
  for (const cls of model.classes) {
    if (cls.device_ids.length === 0) add(`class ${cls.label}: has no concrete devices`);
    for (const id of cls.device_ids) {
      if (!deviceIds.has(id)) add(`class ${cls.label}: unknown device ${id}`);
      const device = model.deviceMap.get(id);
      if (device && device.class !== cls.label) add(`class ${cls.label}: device ${id} has class ${device.class}`);
    }
    if (!t.has(`classes.${cls.label}.intro`)) add(`locale en: missing classes.${cls.label}.intro`);
  }
  for (const device of model.devices) {
    if (device.role !== 'transfer' && !classDeviceIds.has(device.id)) add(`device ${device.id}: not listed in any public class`);
    if (!['compute', 'transfer'].includes(device.role)) add(`device ${device.id}: role must be compute or transfer`);
    if (device.role === 'compute' && !classLabels.includes(device.class)) add(`device ${device.id}: invalid class ${device.class}`);
    if (device.role === 'transfer' && device.class !== null) add(`device ${device.id}: transfer endpoints must not be in a public compute class`);
    if (!device.rust_path || !device.rust_path.includes('::')) add(`device ${device.id}: rust_path missing`);
    const crateRoot = device.crate.replaceAll('-', '_');
    if (!device.docs_rs_path.startsWith(`${crateRoot}/`)) {
      add(`device ${device.id}: docs_rs_path must start with ${crateRoot}/`);
    }
    if (!t.has(`runtimes.${device.runtime_key}`)) add(`device ${device.id}: unknown runtime_key ${device.runtime_key}`);
    if (device.platform_key && !t.has(`condition_values.platform.${device.platform_key}`)) {
      add(`device ${device.id}: unknown platform_key ${device.platform_key}`);
    }
    if (!device.source_refs?.length) add(`device ${device.id}: source_refs must be non-empty`);
    for (const ref of device.source_refs ?? []) {
      const target = path.join(model.rootDir, ref);
      if (!fs.existsSync(target)) add(`device ${device.id}: source_ref does not exist: ${ref}`);
    }
    if (device.feature_note_key && !t.has(device.feature_note_key)) {
      add(`device ${device.id}: unknown feature_note_key ${device.feature_note_key}`);
    }
    if (device.note_key && !t.has(device.note_key)) add(`device ${device.id}: unknown note_key ${device.note_key}`);
    if (!device.features?.length) add(`device ${device.id}: features must be non-empty`);
  }
  for (const alias of model.aliases) {
    if (deviceIds.has(alias.name)) add(`alias ${alias.name}: aliases must not also be concrete device ids`);
    if (new Set(alias.name ? [alias.name] : []).size === 0) add('alias with empty name');
    if (!alias.targets?.length) add(`alias ${alias.name}: targets must be non-empty`);
    for (const target of alias.targets ?? []) {
      if (!deviceIds.has(target)) add(`alias ${alias.name}: unknown target ${target}`);
    }
    if (!t.has(alias.note_key)) add(`alias ${alias.name}: unknown note key ${alias.note_key}`);
    for (const ref of alias.source_refs ?? []) {
      if (!fs.existsSync(path.join(model.rootDir, ref))) add(`alias ${alias.name}: source_ref does not exist: ${ref}`);
    }
  }
  const aliasByName = new Map(model.aliases.map((a) => [a.name, a]));
  for (const [name, expectedTargets] of [
    ['DeviceCpu', ['DeviceCpuSerial', 'DeviceFaer']],
    ['DeviceBLAS', classForLabel(model, 'CPU BLAS').device_ids],
    ['DeviceHipPinned', ['DeviceCudaPinned']],
  ]) {
    const alias = aliasByName.get(name);
    if (!alias) add(`required alias ${name} is missing`);
    else if (JSON.stringify(alias.targets) !== JSON.stringify(expectedTargets)) {
      add(`alias ${name}: targets must be ${expectedTargets.join(', ')}`);
    }
  }
  for (const device of model.devices) {
    const expected = model.aliases.filter((a) => a.targets.includes(device.id)).map((a) => a.name);
    const actual = device.aliases ?? [];
    if (JSON.stringify([...actual].sort()) !== JSON.stringify([...expected].sort())) {
      add(`device ${device.id}: aliases field ${JSON.stringify(actual)} must match alias register ${JSON.stringify(expected)}`);
    }
  }

  // Evidence register.
  if (new Set(model.evidence.map((e) => e.id)).size !== model.evidence.length) add('duplicate evidence ids');
  const evidenceById = model.evidenceMap;
  for (const ev of model.evidence) {
    if (!['source', 'test', 'ci', 'manual'].includes(ev.type)) add(`evidence ${ev.id}: invalid type ${ev.type}`);
    if (!t.has(`evidence.${ev.id}.title`) || !t.has(`evidence.${ev.id}.scope`)) add(`evidence ${ev.id}: missing locale title/scope`);
    if (!tZh.has(`evidence.${ev.id}.title`) || !tZh.has(`evidence.${ev.id}.scope`)) add(`evidence ${ev.id}: missing zh title/scope`);
    if (ev.kind && !ALLOWED_EVIDENCE_KINDS.has(ev.kind)) add(`evidence ${ev.id}: invalid kind ${ev.kind}`);
    for (const p of ev.paths ?? []) {
      if (path.isAbsolute(p) || p.includes('..')) add(`evidence ${ev.id}: path must be workspace-relative: ${p}`);
      else if (!fs.existsSync(path.join(model.rootDir, p))) add(`evidence ${ev.id}: path does not exist: ${p}`);
    }
    if (ev.type === 'manual') {
      for (const field of ['host', 'device', 'driver', 'date', 'commit']) {
        if (!ev[field]) add(`manual evidence ${ev.id}: missing ${field}`);
      }
      if (ev.date && !/^\d{4}-\d{2}-\d{2}$/.test(ev.date)) add(`manual evidence ${ev.id}: date must be YYYY-MM-DD`);
      if (!/^[0-9a-f]{40}$/.test(ev.commit ?? '')) add(`manual evidence ${ev.id}: commit must be a full 40-character git commit`);
      if (!ev.libraries || Object.keys(ev.libraries).length === 0) add(`manual evidence ${ev.id}: libraries must be nonzero`);
      for (const key of Object.keys(ev.libraries ?? {})) {
        if (!t.has(`manual.library_labels.${key}`)) add(`manual evidence ${ev.id}: missing library label ${key}`);
      }
      if (!Array.isArray(ev.commands) || ev.commands.length === 0) add(`manual evidence ${ev.id}: commands required`);
      for (const cmd of ev.commands ?? []) {
        if (!cmd.includes('--test-threads=1')) add(`manual evidence ${ev.id}: command must pass --test-threads=1: ${cmd}`);
        if (cmd.includes('--no-run')) add(`manual evidence ${ev.id}: manual command must not be --no-run: ${cmd}`);
        if (/\bssh\b|tailscale|scp\b/.test(cmd)) add(`manual evidence ${ev.id}: command must be locally reproducible, no remote/login: ${cmd}`);
      }
      const outcome = ev.outcome;
      if (!outcome || outcome.status !== 'passed') add(`manual evidence ${ev.id}: outcome.status must be "passed"`);
      const cmdCount = ev.commands?.length ?? 0;
      for (const key of ['entry_eigh', 'entry_eigvalsh', 'linalg_entries']) {
        const part = outcome?.[key];
        if (!part) add(`manual evidence ${ev.id}: outcome.${key} is required`);
        else {
          if (!(part.passed > 0)) add(`manual evidence ${ev.id}: outcome.${key}.passed must be positive`);
          if (!(part.command_index >= 0 && part.command_index < cmdCount)) {
            add(`manual evidence ${ev.id}: outcome.${key}.command_index out of range`);
          }
        }
      }
      if (outcome?.linalg_entries) {
        const { passed, defined, gated_out: gatedOut } = outcome.linalg_entries;
        if (!(defined >= passed)) add(`manual evidence ${ev.id}: linalg_entries defined must be >= passed`);
        if (passed !== defined - gatedOut) {
          add(`manual evidence ${ev.id}: linalg_entries passed must equal defined - gated_out`);
        }
      }
      if (ev.id === 'manual.hip' && !(outcome?.eigh_manifest?.passed > 0)) {
        add('manual evidence manual.hip: outcome.eigh_manifest is required');
      }
      if (ev.id === 'manual.cuda' && outcome?.eigh_manifest) {
        add('manual evidence manual.cuda: unexpected eigh_manifest (not recorded in CUDA run)');
      }
    } else if (ev.type === 'ci') {
      if (!ev.workflow) add(`CI evidence ${ev.id}: workflow is required`);
      else if (!fs.existsSync(path.join(model.rootDir, ev.workflow))) add(`CI evidence ${ev.id}: workflow does not exist: ${ev.workflow}`);
      if (!EVIDENCE_LEVELS.includes(ev.verification)) add(`CI evidence ${ev.id}: invalid verification level ${ev.verification}`);
      if (!Array.isArray(ev.commands) || ev.commands.length === 0) add(`CI evidence ${ev.id}: commands required`);
      let workflowText = '';
      if (ev.workflow && fs.existsSync(path.join(model.rootDir, ev.workflow))) {
        workflowText = fs.readFileSync(path.join(model.rootDir, ev.workflow), 'utf8');
      }
      for (const cmd of ev.commands ?? []) {
        if (workflowText && !workflowText.includes(cmd)) {
          add(`CI evidence ${ev.id}: command is not present verbatim in ${ev.workflow}: ${cmd}`);
        }
        if (ev.verification === 'runtime-CI') {
          const commandIssue = runtimeCiCommandIssue(cmd);
          if (commandIssue) add(`CI evidence ${ev.id}: ${commandIssue}`);
        }
        if (ev.verification === 'compile-only' && !cmd.includes('--no-run') && !cmd.includes('cargo clippy')) {
          add(`CI evidence ${ev.id}: compile-only command must compile without running or run clippy: ${cmd}`);
        }
        if (cmd.includes('cargo test') && !cmd.includes('--no-run') && !cmd.includes('--test-threads=1')) {
          add(`CI evidence ${ev.id}: every cargo test command must pass --test-threads=1: ${cmd}`);
        }
        if (ev.verification === 'host-CI-only' && cmd.includes('--no-run')) {
          add(`CI evidence ${ev.id}: host-CI-only command must execute host tests, not --no-run`);
        }
      }
    } else {
      if (!ev.paths?.length) add(`${ev.type} evidence ${ev.id}: paths must be non-empty`);
    }
  }

  // Records: exact coverage and closed enums.
  if (model.records.length !== model.forms.length * model.devices.length) {
    add(`record count must be ${model.forms.length * model.devices.length}, found ${model.records.length}`);
  }
  const seenRecordIds = new Set();
  const seenPairs = new Set();
  const expectedSourceForDevice = {
    DeviceCpuSerial: ['source.serial'],
    DeviceFaer: ['source.faer'],
    DeviceOpenBLAS: ['source.openblas'],
    DeviceMKL: ['source.mkl'],
    DeviceBLIS: ['source.blis'],
    DeviceAOCL: ['source.aocl'],
    DeviceKML: ['source.kml', 'source.kml-eigvalsh-2d-only'],
    DeviceAccelerate: ['source.accelerate'],
    DeviceCuda: ['source.cuda'],
    DeviceHip: ['source.hip'],
    DeviceCudaPinned: ['source.pinned'],
  };
  const kmlTwoDForms = new Set(kml2dForms(model));

  for (const r of model.records) {
    const id = r.id;
    const where = `record ${id}`;
    const form = model.formMap.get(r.form);
    const device = model.deviceMap.get(r.device);
    if (!form) {
      add(`${where}: unknown form ${r.form}`);
      continue;
    }
    if (!device) {
      add(`${where}: unknown device ${r.device}`);
      continue;
    }
    const pairKey = `${r.form}@${r.device}`;
    if (seenRecordIds.has(id)) add(`${where}: duplicate record id`);
    if (seenPairs.has(pairKey)) add(`${where}: duplicate form × device pair`);
    seenRecordIds.add(id);
    seenPairs.add(pairKey);
    if (id !== pairKey) add(`${where}: id must be ${pairKey}`);
    if (r.api !== form.api) add(`${where}: api ${r.api} does not match form api ${form.api}`);
    if (r.device_class !== (device.role === 'compute' ? device.class : null)) {
      add(`${where}: device_class must be ${device.role === 'compute' ? device.class : null}`);
    }
    if (!STATUS_ORDER.includes(r.status)) add(`${where}: invalid status ${JSON.stringify(r.status)}`);
    if (!ROUTE_ORDER.includes(r.route)) add(`${where}: invalid route ${JSON.stringify(r.route)}`);
    if (!VERIFICATION_ORDER.includes(r.verification)) add(`${where}: invalid verification ${JSON.stringify(r.verification)}`);
    if (!ALLOWED_LIFECYCLE.has(r.lifecycle)) add(`${where}: invalid lifecycle ${JSON.stringify(r.lifecycle)}`);
    if (!Array.isArray(r.behavior)) add(`${where}: behavior must be an array`);
    if (!Array.isArray(r.conditions)) add(`${where}: conditions must be an array`);
    if (!Array.isArray(r.evidence) || r.evidence.length === 0) add(`${where}: evidence must be non-empty`);
    if (new Set(r.evidence ?? []).size !== (r.evidence ?? []).length) add(`${where}: duplicate evidence ids`);

    for (const evid of r.evidence ?? []) {
      if (!evidenceById.has(evid)) add(`${where}: unknown evidence id ${evid}`);
    }
    const evTypes = (r.evidence ?? []).map((id) => evidenceById.get(id)?.type).filter(Boolean);
    const sourceIds = (r.evidence ?? []).filter((id) => evidenceById.get(id)?.type === 'source');
    if (!sourceIds.length) add(`${where}: must reference a source evidence entry`);
    if (device.role === 'compute') {
      const expectedSources = expectedSourceForDevice[device.id] ?? [];
      if (!sourceIds.some((id) => expectedSources.includes(id))) {
        add(`${where}: must reference device-specific source evidence (${expectedSources.join(' or ')})`);
      }
    }
    for (const b of r.behavior ?? []) {
      if (!t.has(`behaviors.${b}`)) add(`${where}: unknown behavior key ${b}`);
    }
    const faerStandard = device.id === 'DeviceFaer' && ['eigh.standard', 'eigvalsh.standard.2d', 'eigvalsh.standard.stacked'].includes(r.form);
    if (faerStandard && !(r.behavior ?? []).includes('faer_standard_overloads')) {
      add(`${where}: Faer standard forms must record faer_standard_overloads`);
    }
    if (!faerStandard && (r.behavior ?? []).includes('faer_standard_overloads')) {
      add(`${where}: faer_standard_overloads is only valid on Faer standard forms`);
    }
    if (r.route_detail && !t.has(`route_details.${r.route_detail}`)) add(`${where}: unknown route_detail ${r.route_detail}`);
    if (device.id === 'DeviceKML' && kmlTwoDForms.has(r.form)) {
      const expectedRouteDetail = r.form === 'eigvalsh.standard.2d' ? 'cpu.kml-eigvalsh-standard' : 'cpu.kml-eigvalsh-generalized';
      if (r.route_detail !== expectedRouteDetail) {
        add(`${where}: KML 2-D tuple eigvalsh must use route_detail ${expectedRouteDetail}`);
      }
    }

    // Status / route / verification / gap consistency.
    if (r.status === 'not implemented') {
      if (r.route !== 'none') add(`${where}: not implemented must have route none`);
      if (r.verification !== 'not verified') add(`${where}: not implemented must be not verified`);
      if (!['absent', 'runtime-refusal'].includes(r.gap_kind)) add(`${where}: not implemented must have gap_kind absent or runtime-refusal`);
      if (!r.reason) add(`${where}: not implemented must carry a reason`);
      if (r.route_detail !== null) add(`${where}: not implemented must not carry a route_detail`);
      if ((r.behavior ?? []).length) add(`${where}: not implemented must not record behaviors`);
      if ((r.evidence ?? []).some((id) => ['manual'].includes(evidenceById.get(id)?.type))) add(`${where}: not implemented must not cite manual evidence`);
    } else if (r.status === 'not applicable') {
      if (r.route !== 'none') add(`${where}: not applicable must have route none`);
      if (r.verification !== 'not verified') add(`${where}: not applicable must be not verified`);
      if (r.gap_kind !== 'transfer-endpoint') add(`${where}: not applicable must have gap_kind transfer-endpoint`);
      if (r.reason !== 'transfer_endpoint') add(`${where}: not applicable must have reason transfer_endpoint`);
      if (r.route_detail !== null || (r.behavior ?? []).length) add(`${where}: not applicable must not carry route detail or behaviors`);
      if (device.role !== 'transfer') add(`${where}: not applicable is only for transfer endpoints`);
    } else {
      if (!['implemented', 'conditional'].includes(r.status)) {
        add(`${where}: invalid status/route combination`);
      }
      if (r.gap_kind !== null) add(`${where}: ${r.status} records must have gap_kind null`);
      if (r.reason !== null) add(`${where}: ${r.status} records must have reason null`);
      if (r.route === 'none') add(`${where}: ${r.status} records must have a route`);
      if (!r.route_detail) add(`${where}: ${r.status} records must carry route_detail`);
      if (device.role !== 'compute') add(`${where}: non-compute devices cannot implement compute forms`);
      if (r.status === 'conditional' && r.verification !== 'runtime-manual') {
        add(`${where}: conditional records must be runtime-manual`);
      }
      if (r.status === 'implemented') {
        if (r.verification === 'runtime-manual') add(`${where}: implemented records cannot be runtime-manual`);
        if (r.verification === 'not verified') add(`${where}: implemented records cannot be not verified`);
      }
      if (!evTypes.includes('test')) add(`${where}: ${r.status} records must reference test evidence`);
      if (!evTypes.includes('ci')) add(`${where}: ${r.status} records must reference CI evidence`);
      const ciRefs = (r.evidence ?? []).map((id) => evidenceById.get(id)).filter((ev) => ev?.type === 'ci');
      const verificationIssue = verificationCiIssue(
        r.verification,
        ciRefs.map((ev) => ev.verification),
      );
      if (verificationIssue) add(`${where}: ${verificationIssue}`);
      if (r.verification === 'runtime-manual') {
        const manualRefs = (r.evidence ?? []).map((id) => evidenceById.get(id)).filter((ev) => ev?.type === 'manual');
        if (manualRefs.length !== 1) add(`${where}: runtime-manual records must reference exactly one manual evidence entry`);
        const expectedManualId = { DeviceCuda: 'manual.cuda', DeviceHip: 'manual.hip' }[device.id];
        if (expectedManualId && !manualRefs.some((ev) => ev.id === expectedManualId)) {
          add(`${where}: runtime-manual record must reference ${expectedManualId}`);
        }
        if (r.status === 'conditional' && (r.behavior ?? []).filter((b) => /compute_policy|failure_policy|canonicalization/.test(b)).length === 0) {
          add(`${where}: conditional GPU records must record compute/failure policy behavior`);
        }
      }
    }
    if (evTypes.includes('manual') && r.verification !== 'runtime-manual') {
      add(`${where}: manual evidence may only be cited by runtime-manual records`);
    }
    if (r.status === 'not implemented' || r.status === 'not applicable') {
      const forbidden = (r.evidence ?? []).map((id) => evidenceById.get(id)).filter((ev) => ev && (ev.type === 'manual' || (ev.type === 'ci' && ev.verification !== 'compile-only')));
      if (forbidden.length) add(`${where}: gap record must not cite runtime/manual evidence (${forbidden.map((e) => e.id).join(', ')})`);
      if (r.status === 'not implemented') {
        const ciRefs = (r.evidence ?? []).map((id) => evidenceById.get(id)).filter((ev) => ev?.type === 'ci');
        if (ciRefs.length) add(`${where}: not implemented gap records must not cite CI evidence`);
      }
    }

    // Evidence-level / device alignment for CI and manual references.
    for (const evid of r.evidence ?? []) {
      const ev = evidenceById.get(evid);
      if (!ev) continue;
      if (ev.type === 'ci') {
        if (ev.verification === 'runtime-CI' && r.verification !== 'runtime-CI') {
          add(`${where}: cites runtime-CI evidence ${evid} but its verification is ${r.verification}`);
        }
        if (ev.verification === 'host-CI-only' && !['runtime-manual', 'host-CI-only'].includes(r.verification)) {
          add(`${where}: cites host-CI-only evidence ${evid} outside a runtime-manual or host-CI-only record`);
        }
        if (ev.verification === 'compile-only' && r.verification === 'runtime-CI') {
          add(`${where}: runtime-CI record cites compile-only evidence ${evid}`);
        }
      }
      if (ev.type === 'manual') {
        const expectedDevice = { 'manual.cuda': 'DeviceCuda', 'manual.hip': 'DeviceHip' }[ev.id];
        if (expectedDevice !== r.device) add(`${where}: cites ${ev.id} for device ${r.device}`);
        if (r.verification !== 'runtime-manual') add(`${where}: cites manual evidence without runtime-manual verification`);
      }
    }

    // Conditions.
    const conds = r.conditions ?? [];
    const byKind = new Map();
    for (const c of conds) {
      if (!c || typeof c.kind !== 'string') {
        add(`${where}: condition without kind`);
        continue;
      }
      if (!['feature', 'runtime', 'dtype', 'shape', 'layout', 'platform', 'runtime-trigger', 'evidence-context', 'compute-policy', 'failure-policy', 'manual-evidence', 'driver-standard', 'driver-generalized'].includes(c.kind)) {
        add(`${where}: unknown condition kind ${c.kind}`);
      }
      if (c.kind !== 'feature' && byKind.has(c.kind)) add(`${where}: duplicate condition kind ${c.kind}`);
      if (!byKind.has(c.kind)) byKind.set(c.kind, c);
    }
    const expectedFeatures = device.features.filter((f) => f.features.length > 0);
    const featureConds = conds.filter((c) => c.kind === 'feature');
    if (device.role === 'transfer') {
      if (conds.length !== 0) add(`${where}: transfer endpoint records must not carry conditions`);
    } else {
      const isRouteRecord = r.status === 'implemented' || r.status === 'conditional';
      const expectedFeatureKey = expectedFeatures.map((f) => `${f.crate}:${f.features.join(',')}`).sort();
      const actualFeatureKey = featureConds.map((c) => `${c.crate}:${(c.values ?? []).join(',')}`).sort();
      if (isRouteRecord && JSON.stringify(expectedFeatureKey) !== JSON.stringify(actualFeatureKey)) {
        add(`${where}: feature conditions must match device features (${expectedFeatureKey.join('; ')})`);
      }
      if (isRouteRecord && device.id !== 'DeviceCpuSerial') {
        if (!byKind.has('runtime') || byKind.get('runtime').value !== device.runtime_key) {
          add(`${where}: runtime condition must be ${device.runtime_key}`);
        }
      } else if (!isRouteRecord && device.id === 'DeviceCpuSerial' && byKind.has('runtime')) {
        add(`${where}: serial records must not carry a runtime condition`);
      }
      if (byKind.has('runtime') && byKind.get('runtime').value !== device.runtime_key) {
        add(`${where}: runtime condition must be ${device.runtime_key}`);
      }
      const shapeCond = byKind.get('shape');
      if (shapeCond && shapeCond.value !== SHAPE_BY_FORM[r.form]) {
        add(`${where}: shape condition ${shapeCond.value} must be ${SHAPE_BY_FORM[r.form]}`);
      }
      const requiresShape = isRouteRecord || (device.id === 'DeviceKML' && r.status === 'not implemented' && r.reason === 'kml_stacked_refused');
      if (requiresShape && !shapeCond) add(`${where}: shape condition required`);
      if (!requiresShape && shapeCond) add(`${where}: unexpected shape condition for a gap record`);
      if (byKind.has('layout') && byKind.get('layout').value !== 'device-order') add(`${where}: layout condition must be device-order`);
      if (requiresShape && !byKind.has('layout')) add(`${where}: layout condition required`);
      const dtypeCond = byKind.get('dtype');
      if (dtypeCond) {
        if (!dtypeCond.values?.length) add(`${where}: dtype values required`);
        for (const dtype of dtypeCond.values ?? []) {
          if (!ALLOWED_DTYPES.has(dtype)) add(`${where}: invalid dtype ${dtype}`);
        }
      }
      if (isRouteRecord && !dtypeCond) add(`${where}: dtype condition required`);

      // Accelerate-only platform and gate conditions.
      if (device.id === 'DeviceAccelerate' && isRouteRecord) {
        if (byKind.get('platform')?.value !== 'macos-15-arm64') add(`${where}: Accelerate must record platform macos-15-arm64`);
        if (r.form.endsWith('.builder')) {
          if (byKind.get('evidence-context')?.value !== 'accelerate-builder') add(`${where}: Accelerate builder must record evidence-context accelerate-builder`);
          if (byKind.has('runtime-trigger')) add(`${where}: Accelerate builder must not record runtime-trigger`);
        } else {
          if (byKind.get('runtime-trigger')?.value !== 'accelerate') add(`${where}: Accelerate non-builder must record runtime-trigger accelerate`);
          if (byKind.has('evidence-context')) add(`${where}: Accelerate non-builder must not record evidence-context`);
        }
      } else if (device.id !== 'DeviceAccelerate' || !isRouteRecord) {
        for (const kind of ['platform', 'runtime-trigger', 'evidence-context']) {
          if (byKind.has(kind)) add(`${where}: ${kind} only applies to DeviceAccelerate`);
        }
      }

      // GPU policy and manual conditions.
      const computePolicy = { DeviceCuda: 'cuda', DeviceHip: 'hip' }[device.id];
      if (computePolicy && isRouteRecord) {
        if (byKind.get('compute-policy')?.value !== computePolicy) add(`${where}: compute-policy must be ${computePolicy}`);
        if (byKind.get('failure-policy')?.value !== 'cuda-hip') add(`${where}: failure-policy must be cuda-hip`);
        const manualCond = byKind.get('manual-evidence');
        const expectedManual = { DeviceCuda: 'manual.cuda', DeviceHip: 'manual.hip' }[device.id];
        if (!manualCond || manualCond.evidence !== expectedManual) add(`${where}: manual-evidence condition must be ${expectedManual}`);
        if (r.verification !== 'runtime-manual') add(`${where}: GPU compute records must be runtime-manual`);
      } else if (!computePolicy || !isRouteRecord) {
        for (const kind of ['compute-policy', 'failure-policy', 'manual-evidence']) {
          if (byKind.has(kind)) add(`${where}: ${kind} only applies to CUDA/HIP`);
        }
      }

      // Builder driver conditions.
      const isBuilder = r.form.endsWith('.builder');
      const cpum = ['DeviceOpenBLAS', 'DeviceMKL', 'DeviceBLIS', 'DeviceAOCL', 'DeviceKML', 'DeviceAccelerate'].includes(device.id);
      if (isBuilder && (cpum || computePolicy)) {
        const standard = cpum ? ['evd', 'ev'] : ['evd'];
        const generalized = cpum ? ['gvd', 'gv'] : ['gvd'];
        if (JSON.stringify(byKind.get('driver-standard')?.values) !== JSON.stringify(standard)) {
          add(`${where}: driver-standard must be ${standard.join(', ')}`);
        }
        if (JSON.stringify(byKind.get('driver-generalized')?.values) !== JSON.stringify(generalized)) {
          add(`${where}: driver-generalized must be ${generalized.join(', ')}`);
        }
      } else {
        if (byKind.has('driver-standard') || byKind.has('driver-generalized')) {
          add(`${where}: driver conditions only apply to implemented builder records`);
        }
      }
    }

    // KML-specific behavior nuance.
    if (r.behavior.includes('kml_discard_eigenvectors')) {
      if (!(device.id === 'DeviceKML' && kmlTwoDForms.has(r.form))) {
        add(`${where}: kml_discard_eigenvectors is only valid on DeviceKML 2-D tuple eigvalsh records`);
      }
    }
    if (r.behavior.includes('kml_builder_no_eigenvectors')) {
      if (!(device.id === 'DeviceKML' && r.form === 'eigvalsh.builder')) {
        add(`${where}: kml_builder_no_eigenvectors is only valid on the DeviceKML eigvalsh.builder record`);
      }
    }
    if (device.id === 'DeviceKML' && (r.form === 'eigvalsh.standard.stacked' || r.form === 'eigvalsh.generalized.stacked')) {
      if (r.behavior.length) add(`${where}: KML stacked eigvalsh refusal must record no solver behaviors`);
      if (r.status !== 'not implemented') add(`${where}: KML stacked eigvalsh must be not implemented`);
    }
  }
  for (const [locale, tr] of [['en', t], ['zh-hans', tZh]]) {
    const kmlStandard = tr('route_details.cpu.kml-eigvalsh-standard');
    const kmlGeneralized = tr('route_details.cpu.kml-eigvalsh-generalized');
    if (!kmlStandard.includes('?SYEVD') || kmlStandard.includes('?SYGVD')) {
      add(`locale ${locale}: KML standard route detail must name only ?SYEVD`);
    }
    if (!kmlGeneralized.includes('?SYGVD') || kmlGeneralized.includes('?SYEVD')) {
      add(`locale ${locale}: KML generalized route detail must name only ?SYGVD`);
    }
    const kmlBuilder = tr('behaviors.kml_builder_no_eigenvectors');
    if (!kmlBuilder.includes('eigvals_only') || !kmlBuilder.includes('InvalidValue')) {
      add(`locale ${locale}: KML builder behavior must state the caller-set eigvals_only and InvalidValue refusal`);
    }
    const faerOverloads = tr('behaviors.faer_standard_overloads');
    if (!faerOverloads.includes('(a, None)') || !faerOverloads.includes('(a, Some(uplo))')) {
      add(`locale ${locale}: Faer standard overload behavior must name (a, None) and (a, Some(uplo))`);
    }
    const accelContext = tr('condition_values.evidence-context.accelerate-builder');
    if (!accelContext.includes('DeviceAccelerate') || /(?:does not execute|not executed|不执行)/.test(accelContext)) {
      add(`locale ${locale}: Accelerate builder evidence context must be scoped to DeviceAccelerate and not claim builders are unexecuted`);
    }
  }
  if (!t('condition_values.evidence-context.accelerate-builder').includes('no successful builder solve')) {
    add('locale en: Accelerate builder evidence context must state no successful builder solve');
  }
  if (!t('behaviors.kml_builder_no_eigenvectors').includes('does not set')) {
    add('locale en: KML builder behavior must state the builder does not set eigvals_only');
  }
  for (const form of model.forms) {
    for (const device of model.devices) {
      if (!seenPairs.has(`${form.id}@${device.id}`)) add(`missing record ${form.id}@${device.id}`);
    }
  }

  // Device × API alignment with implementors is checked by scanImplementors.
  // Evidence completeness: every entry must be referenced.
  const referenced = new Set(model.records.flatMap((r) => r.evidence));
  for (const ev of model.evidence) {
    if (!referenced.has(ev.id)) add(`evidence ${ev.id}: is not referenced by any record`);
  }
  if (JSON.stringify(evidenceIdsForRecords(model, recordsFor(model, { api: 'eigh' }))) === '[]') {
    add('eigh records reference no evidence');
  }

  // CPU backend invariants.
  const cpuIds = classForLabel(model, 'CPU BLAS').device_ids;
  for (const deviceId of cpuIds) {
    const records = recordsFor(model, { device: deviceId });
    if (records.length !== model.forms.length) add(`CPU backend ${deviceId}: expected ${model.forms.length} records, found ${records.length}`);
  }
  const openblasVerifs = uniqueInOrder(recordsFor(model, { device: 'DeviceOpenBLAS' }).map((r) => r.verification));
  if (JSON.stringify(openblasVerifs) !== JSON.stringify(['runtime-CI'])) add('DeviceOpenBLAS must be runtime-CI for all recorded forms');
  const accelBuilders = recordsFor(model, { device: 'DeviceAccelerate' }).filter((r) => r.form.endsWith('.builder'));
  if (accelBuilders.some((r) => r.verification !== 'compile-only')) add('DeviceAccelerate builder forms must be compile-only');
  const accelNonBuilders = recordsFor(model, { device: 'DeviceAccelerate' }).filter((r) => !r.form.endsWith('.builder'));
  if (accelNonBuilders.some((r) => r.verification !== 'runtime-CI')) add('DeviceAccelerate non-builder forms must be runtime-CI');
  for (const deviceId of ['DeviceMKL', 'DeviceBLIS', 'DeviceAOCL']) {
    if (recordsFor(model, { device: deviceId }).some((r) => r.verification !== 'compile-only')) {
      add(`${deviceId}: all recorded forms must be compile-only`);
    }
  }
  const kmlGaps = kmlGapForms(model);
  if (JSON.stringify(kmlGaps) !== JSON.stringify(['eigvalsh.standard.stacked', 'eigvalsh.generalized.stacked'])) {
    add(`DeviceKML gaps must be the two stacked eigvalsh forms, found ${kmlGaps.join(', ')}`);
  }
  for (const form of allFormIds(model)) {
    const r = oneRecord(model, form, 'DeviceKML');
    if (form === 'eigvalsh.standard.stacked' || form === 'eigvalsh.generalized.stacked') {
      if (r.verification !== 'not verified') add(`DeviceKML ${form}: must be not verified`);
    } else if (r.verification !== 'compile-only') {
      add(`DeviceKML ${form}: must be compile-only`);
    }
  }
  // Faer gaps must match the recorded absent forms.
  for (const api of ['eigh', 'eigvalsh']) {
    for (const form of faerGapForms(model, api)) {
      const r = oneRecord(model, form, 'DeviceFaer');
      if (r.status !== 'not implemented') add(`DeviceFaer ${form}: expected not implemented`);
    }
  }
  if (JSON.stringify(faerGapForms(model, 'eigh')) !== JSON.stringify(['eigh.standard.mutable', 'eigh.builder'])) {
    add('DeviceFaer eigh gaps must be eigh.standard.mutable and eigh.builder');
  }
  if (JSON.stringify(faerGapForms(model, 'eigvalsh')) !== JSON.stringify(['eigvalsh.generalized.2d', 'eigvalsh.generalized.stacked', 'eigvalsh.builder'])) {
    add('DeviceFaer eigvalsh gaps must be generalized.2d, generalized.stacked, and builder');
  }
  // Serial: all nine not implemented, no implementor implied.
  for (const r of recordsFor(model, { device: 'DeviceCpuSerial' })) {
    if (r.status !== 'not implemented') add(`DeviceCpuSerial ${r.form}: must be not implemented`);
  }
  // Transfer endpoint: all nine not applicable.
  for (const r of recordsFor(model, { device: 'DeviceCudaPinned' })) {
    if (r.status !== 'not applicable') add(`DeviceCudaPinned ${r.form}: must be not applicable`);
    if (r.device_class !== null) add(`DeviceCudaPinned ${r.form}: device_class must be null`);
  }
  return issues;
}

function classForLabel(model, label) {
  const cls = model.classByLabel.get(label);
  if (!cls) throw new Error(`unknown class ${label}`);
  return cls;
}

// ---------- Source implementor scan ----------

function walkSourceFiles(repoRoot, relDir, out = []) {
  const abs = path.join(repoRoot, relDir);
  if (!fs.existsSync(abs)) return out;
  for (const entry of fs.readdirSync(abs, { withFileTypes: true })) {
    if (['target', 'tests', 'docs', 'book', 'node_modules', '.git'].includes(entry.name)) continue;
    const rel = path.join(relDir, entry.name);
    const full = path.join(repoRoot, rel);
    let stat;
    try {
      stat = fs.statSync(full);
    } catch {
      continue;
    }
    if (stat.isDirectory()) walkSourceFiles(repoRoot, rel, out);
    else if (stat.isFile() && entry.name.endsWith('.rs')) out.push(rel.split(path.sep).join('/'));
  }
  return out;
}

export function scanImplementors(model) {
  const issues = [];
  const rootDirs = ['rstsr-linalg-traits/src', 'rstsr-core/src'];
  const deviceDir = path.join(model.rootDir, 'crates-device');
  if (fs.existsSync(deviceDir)) {
    for (const entry of fs.readdirSync(deviceDir, { withFileTypes: true })) {
      if (entry.isDirectory()) rootDirs.push(`crates-device/${entry.name}/src`);
    }
  }
  const files = [];
  for (const dir of rootDirs) walkSourceFiles(model.rootDir, dir, files);
  const found = [];
  for (const rel of files) {
    if (rel.includes('/docs/')) continue;
    const text = fs.readFileSync(path.join(model.rootDir, rel), 'utf8');
    const lines = text.split(/\r?\n/);
    for (let index = 0; index < lines.length; index += 1) {
      const line = lines[index];
      if (!/\b(EighAPI|EigvalshAPI)\b/.test(line)) continue;
      if (!/\bimpl\b/.test(line)) continue;
      const generic = line.match(/\b(EighAPI|EigvalshAPI)\s*<\s*([A-Za-z0-9_:]+)\s*>/);
      if (generic) {
        found.push({ api: generic[1] === 'EighAPI' ? 'eigh' : 'eigvalsh', token: generic[2], file: rel, line: index + 1 });
        continue;
      }
      const plain = line.match(/\b(EighAPI|EigvalshAPI)\b[^\n]*\bfor\s+([A-Za-z_][A-Za-z0-9_:]*)/);
      if (plain) {
        found.push({ api: plain[1] === 'EighAPI' ? 'eigh' : 'eigvalsh', token: plain[2], file: rel, line: index + 1 });
      }
    }
  }
  const implementorDevices = { eigh: new Set(), eigvalsh: new Set() };
  for (const entry of found) {
    const { api, token, file, line } = entry;
    let targets = [];
    if (token.startsWith('Device')) {
      if (model.deviceMap.has(token)) {
        targets = [token];
      } else if (token === 'DeviceBLAS') {
        targets = model.classByLabel.get('CPU BLAS').device_ids;
      } else if (file.startsWith('crates-device/rstsr-hip/') && token === 'DeviceCuda') {
        targets = ['DeviceHip'];
      } else {
        issues.push(`source scan: ${file}:${line}: unregistered implementor device token ${token}`);
        continue;
      }
      if (file.startsWith('crates-device/rstsr-hip/') && token === 'DeviceCuda') targets = ['DeviceHip'];
    } else {
      // Generic token (e.g. D): not a concrete device registration.
      continue;
    }
    for (const target of targets) {
      if (!model.deviceMap.has(target)) {
        issues.push(`source scan: ${file}:${line}: maps to unregistered device ${target}`);
        continue;
      }
      implementorDevices[api].add(target);
    }
  }
  for (const api of ['eigh', 'eigvalsh']) {
    if (implementorDevices[api].size === 0) issues.push(`source scan: no concrete ${api === 'eigh' ? 'EighAPI' : 'EigvalshAPI'} implementors found`);
    for (const device of model.devices) {
      const records = recordsFor(model, { api, device: device.id });
      const hasRoute = records.some((r) => r.status === 'implemented' || r.status === 'conditional');
      const hasImplementor = implementorDevices[api].has(device.id);
      if (device.role === 'transfer') {
        if (hasImplementor) issues.push(`source scan: transfer endpoint ${device.id} must not implement ${api} compute traits`);
        if (hasRoute) issues.push(`ledger: transfer endpoint ${device.id} must not have ${api} implemented/conditional records`);
        continue;
      }
      if (hasImplementor && !hasRoute) {
        issues.push(`source scan: ${device.id} implements ${api === 'eigh' ? 'EighAPI' : 'EigvalshAPI'} but the ledger has no implemented/conditional ${api} record for it`);
      }
      if (!hasImplementor && hasRoute) {
        issues.push(`ledger: ${device.id} has implemented/conditional ${api} records but no ${api === 'eigh' ? 'EighAPI' : 'EigvalshAPI'} implementor was found in source`);
      }
    }
  }
  return { issues, implementors: found, implementorDevices };
}

// ---------- Metadata freshness ----------

export function parseFrontMatter(text) {
  const match = text.match(/^---\r?\n([\s\S]*?)\r?\n---(?:\r?\n|$)/);
  if (!match) return null;
  const parseScalar = (raw) => {
    const value = raw.trim();
    if ((value.startsWith('"') && value.endsWith('"')) || (value.startsWith("'") && value.endsWith("'"))) {
      return value.slice(1, -1);
    }
    if (value === 'true') return true;
    if (value === 'false') return false;
    return value;
  };
  const fm = {};
  let current = null;
  for (const raw of match[1].split(/\r?\n/)) {
    if (!raw.trim()) continue;
    const indent = raw.match(/^\s*/)[0].length;
    if (indent === 0) {
      const kv = raw.match(/^([A-Za-z0-9_-]+):\s*(.*)$/);
      if (!kv) continue;
      const [, key, rest] = kv;
      if (rest.trim() === '') {
        current = key;
        fm[key] = {};
      } else {
        current = null;
        fm[key] = parseScalar(rest);
      }
    } else if (current) {
      const kv = raw.match(/^\s+([A-Za-z0-9_-]+):\s*(.*)$/);
      if (kv) fm[current][kv[1]] = parseScalar(kv[2]);
    }
  }
  return fm;
}

function walkMdxFiles(rootDir, relDir) {
  const out = [];
  const abs = path.join(rootDir, relDir);
  if (!fs.existsSync(abs)) return out;
  const walk = (rel) => {
    const dir = path.join(rootDir, rel);
    for (const entry of fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
      const childRel = `${rel}/${entry.name}`;
      let stat;
      try {
        stat = fs.statSync(path.join(rootDir, childRel));
      } catch {
        continue;
      }
      if (stat.isDirectory()) walk(childRel);
      else if (stat.isFile() && entry.name.endsWith('.mdx')) out.push(childRel);
    }
  };
  walk(relDir);
  return out;
}

export const USER_DOCS_EN_ROOT = 'book/docs';
export const USER_DOCS_ZH_ROOT = 'book/i18n/zh-hans/docusaurus-plugin-content-docs/current';

const RSTSR_CRATE_RE = /^rstsr(?:-[a-z0-9][a-z0-9-]*)?$/;

export function rstsrDocsLinkIssues(label, text, version) {
  const issues = [];
  for (const match of String(text).matchAll(/https:\/\/docs\.rs\/([A-Za-z0-9_.-]+)(?:\/([^\s)"'<>]*))?/g)) {
    const [, crate, path = ''] = match;
    if (!RSTSR_CRATE_RE.test(crate)) continue;
    const pathOnly = path.split(/[?#]/)[0];
    // docs.rs badge images are assets, not documentation links.
    if (pathOnly === 'badge.svg') continue;
    const firstSegment = pathOnly.split('/')[0];
    if (!firstSegment) {
      issues.push(`${label}: RSTSR docs.rs link must pin exact workspace version ${version}: ${match[0]}`);
    } else if (firstSegment !== version) {
      issues.push(`${label}: RSTSR docs.rs link for ${crate} uses version ${firstSegment}, expected exact workspace version ${version}: ${match[0]}`);
    }
  }
  return issues;
}

export function cargoSnippetVersionIssues(label, text, version) {
  const issues = [];
  for (const block of String(text).matchAll(/```([^\n`]*)\n([\s\S]*?)```/g)) {
    const [, info, body] = block;
    if (!/^toml\b/i.test(info.trim())) continue;
    for (const line of body.split(/\r?\n/)) {
      const inline = line.match(/^\s*(rstsr(?:-[a-z0-9][a-z0-9-]*)?)\s*=\s*\{([^}]*)\}\s*(?:#.*)?$/);
      if (inline) {
        const [, crate, fields] = inline;
        const versionMatch = fields.match(/\bversion\s*=\s*["']([^"']*)["']/);
        if (versionMatch) {
          if (versionMatch[1] !== version) {
            issues.push(`${label}: Cargo snippet for ${crate} uses version ${JSON.stringify(versionMatch[1])}, expected workspace version ${JSON.stringify(version)}`);
          }
        } else if (!/\b(?:path|workspace)\s*=/.test(fields)) {
          issues.push(`${label}: Cargo snippet for ${crate} must pin workspace version ${version}`);
        }
        continue;
      }
      const simple = line.match(/^\s*(rstsr(?:-[a-z0-9][a-z0-9-]*)?)\s*=\s*["']([^"']*)["']\s*(?:#.*)?$/);
      if (simple && simple[2] !== version) {
        issues.push(`${label}: Cargo snippet for ${simple[1]} uses version ${JSON.stringify(simple[2])}, expected workspace version ${JSON.stringify(version)}`);
      }
    }
  }
  return issues;
}

export function authoredPageVersionIssues(label, text, version) {
  return [...rstsrDocsLinkIssues(label, text, version), ...cargoSnippetVersionIssues(label, text, version)];
}

export function validateBookMetadata({ rootDir, version }) {
  const issues = [];
  const enPages = walkMdxFiles(rootDir, USER_DOCS_EN_ROOT);
  const zhPages = walkMdxFiles(rootDir, USER_DOCS_ZH_ROOT);
  const enSet = new Set(enPages);
  const zhSet = new Set(zhPages);
  const enByRel = new Map(enPages.map((p) => [p.slice(`${USER_DOCS_EN_ROOT}/`.length), p]));
  const zhByRel = new Map(zhPages.map((p) => [p.slice(`${USER_DOCS_ZH_ROOT}/`.length), p]));
  const checkPage = (rel, locale) => {
    const fm = parseFrontMatter(fs.readFileSync(path.join(rootDir, rel), 'utf8'));
    const found = fm?.rstsr_meta?.rstsr_version;
    if (!fm || typeof fm !== 'object') {
      issues.push(`${rel}: missing YAML front matter`);
      return;
    }
    if (!fm.rstsr_meta || typeof fm.rstsr_meta !== 'object') {
      issues.push(`${rel}: missing rstsr_meta block`);
      return;
    }
    if (found === undefined || found === null || found === '') {
      issues.push(`${rel}: missing rstsr_meta.rstsr_version`);
    } else if (String(found) !== version) {
      issues.push(`${rel}: rstsr_meta.rstsr_version is ${JSON.stringify(found)}, expected root workspace version ${JSON.stringify(version)}`);
    }
  };
  for (const rel of enPages) {
    checkPage(rel, 'en');
    const relKey = rel.slice(`${USER_DOCS_EN_ROOT}/`.length);
    if (!zhByRel.has(relKey)) issues.push(`${rel}: missing mapped zh-hans page ${USER_DOCS_ZH_ROOT}/${relKey}`);
  }
  for (const rel of zhPages) {
    checkPage(rel, 'zh-hans');
    const relKey = rel.slice(`${USER_DOCS_ZH_ROOT}/`.length);
    if (!enByRel.has(relKey)) issues.push(`${rel}: zh-hans page has no English source ${USER_DOCS_EN_ROOT}/${relKey}`);
  }
  const authoredPages = [
    ...(fs.existsSync(path.join(rootDir, 'readme.md')) ? ['readme.md'] : []),
    ...enPages,
    ...zhPages,
    ...walkMdxFiles(rootDir, 'book/dev'),
  ];
  for (const rel of authoredPages) {
    const text = fs.readFileSync(path.join(rootDir, rel), 'utf8');
    issues.push(...authoredPageVersionIssues(rel, text, version));
  }
  return { issues, enCount: enPages.length, zhCount: zhPages.length };
}

// ---------- Repository wiring ----------

const REQUIRED_BOOK_WORKFLOW_PATHS = [
  'book/**',
  'Cargo.toml',
  'rstsr-linalg-traits/src/**',
  'rstsr-linalg-traits/tests/**',
  'rstsr-linalg-traits/Cargo.toml',
  'rstsr-core/src/**',
  'rstsr-core/Cargo.toml',
  'rstsr/src/**',
  'rstsr/Cargo.toml',
  'rstsr-blas-traits/src/blas_tests_impl/**',
  'rstsr-blas-traits/Cargo.toml',
  'crates-device/*/src/**',
  'crates-device/*/tests/**',
  'crates-device/*/build.rs',
  'crates-device/*/*.md',
  'crates-device/*/Cargo.toml',
  'rstsr-test-manifest/**',
  'rstsr-agents/adr/**',
  'rstsr-agents/skills/book-doc-conventions/**',
  'rstsr-agents/skills/api-doc-conventions/**',
  '.github/workflows/book-pages.yml',
  '.github/workflows/tier1-linalg-traits.yml',
  '.github/workflows/tier1-openblas.yml',
  '.github/workflows/tier2-accelerate.yml',
  '.github/workflows/tier3-cuda.yml',
  '.github/workflows/tier3-hip.yml',
  '.github/workflows/clippy.yml',
];

function workflowPathFilters(wf) {
  const filters = { push: null, pull_request: null };
  let event = null;
  let inPaths = false;
  for (const line of wf.split(/\r?\n/)) {
    const eventMatch = line.match(/^  (push|pull_request):\s*$/);
    if (eventMatch) {
      event = eventMatch[1];
      filters[event] = [];
      inPaths = false;
      continue;
    }
    if (/^  [A-Za-z_]+:/.test(line)) {
      event = null;
      inPaths = false;
      continue;
    }
    if (event && /^\s+paths:\s*$/.test(line)) {
      inPaths = true;
      continue;
    }
    if (event && inPaths) {
      const item = line.match(/^\s*-\s*["']([^"']+)["']\s*$/);
      if (item) filters[event].push(item[1]);
      else if (/^\s*[A-Za-z_]/.test(line)) inPaths = false;
    }
  }
  return filters;
}

function globCovers(pattern, relPath) {
  if (pattern === relPath) return true;
  if (!pattern.includes('*')) return false;
  const escape = (part) => part.replace(/[.+?^${}()|[\]\\]/g, '\\$&');
  const body = pattern.split('**').map((part) => part.split('*').map(escape).join('[^/]*')).join('.*');
  return new RegExp(`^${body}$`).test(relPath);
}

function evidenceInputsFromRoot(rootDir) {
  const ledgerPath = path.join(rootDir, 'book/docs-harness/data/eigh.json');
  if (!fs.existsSync(ledgerPath)) return [];
  const ledger = JSON.parse(fs.readFileSync(ledgerPath, 'utf8'));
  const inputs = new Set();
  for (const evidence of ledger.evidence ?? []) {
    for (const rel of evidence.paths ?? []) inputs.add(rel);
    if (evidence.workflow) inputs.add(evidence.workflow);
  }
  return [...inputs].sort();
}

export function bookWorkflowPathIssues(wf, evidenceInputs = []) {
  const issues = [];
  const filters = workflowPathFilters(wf);
  if (!filters.push || !filters.pull_request) {
    issues.push('book-pages.yml: must define paths filters for both push and pull_request');
    return issues;
  }
  if (JSON.stringify(filters.push) !== JSON.stringify(filters.pull_request)) {
    issues.push('book-pages.yml: push and pull_request path filters must match');
  }
  for (const event of ['push', 'pull_request']) {
    for (const required of REQUIRED_BOOK_WORKFLOW_PATHS) {
      if (!filters[event].includes(required)) {
        issues.push(`book-pages.yml: ${event} path filter missing ${JSON.stringify(required)}`);
      }
    }
    for (const input of evidenceInputs) {
      if (!filters[event].some((pattern) => globCovers(pattern, input))) {
        issues.push(`book-pages.yml: ${event} path filter does not cover evidence input ${input}`);
      }
    }
  }
  return issues;
}

export function bookWorkflowTranslationBaseIssues(wf) {
  const issues = [];
  const stepStart = wf.indexOf('- name: Check changed user-facing pages are translated');
  if (stepStart < 0) {
    issues.push('book-pages.yml: missing translation diff step');
    return issues;
  }
  const nextStep = wf.indexOf('\n      - name:', stepStart + 1);
  const step = wf.slice(stepStart, nextStep > 0 ? nextStep : undefined);
  for (const [envName, expr] of [
    ['EVENT_NAME', 'github.event_name'],
    ['PUSH_BEFORE', 'github.event.before'],
    ['PR_BASE', 'github.event.pull_request.base.sha'],
  ]) {
    if (!step.includes(`${envName}: \${{ ${expr} }}`)) {
      issues.push(`book-pages.yml: translation diff step must expose ${envName} from ${expr}`);
    }
  }
  const runStart = step.indexOf('run: |');
  if (runStart < 0) {
    issues.push('book-pages.yml: translation diff step must run a script');
    return issues;
  }
  const script = step.slice(runStart + 'run: |'.length);
  if (!/case "\$EVENT_NAME" in/.test(script)) {
    issues.push('book-pages.yml: translation diff base must switch explicitly on EVENT_NAME');
  }
  if (!/pull_request\)\s*\n\s*BASE_SHA="\$PR_BASE"/.test(script)) {
    issues.push('book-pages.yml: pull_request translation diff base must use the PR base');
  }
  if (!/push\)\s*\n\s*BASE_SHA="\$PUSH_BEFORE"/.test(script)) {
    issues.push('book-pages.yml: push translation diff base must use PUSH_BEFORE');
  }
  if (!/\*\)\s*\n\s*BASE_SHA="\$\(git rev-parse --verify HEAD\^ 2>\/dev\/null \|\| git rev-parse HEAD\)"/.test(script)) {
    issues.push('book-pages.yml: workflow_dispatch and other events must fall back explicitly to HEAD^');
  }
  if (!/if \[ -z "\$BASE_SHA" \][\s\S]*?git cat-file -e[\s\S]*?git rev-parse --verify HEAD\^ 2>\/dev\/null \|\| git rev-parse HEAD/.test(script)) {
    issues.push('book-pages.yml: translation diff base must validate the selected commit and fall back to HEAD^');
  }
  if (!/npm run docs:translations -- --base "\$BASE_SHA"/.test(script)) {
    issues.push('book-pages.yml: translation diff step must pass the selected base to docs:translations');
  }
  if (/github\.event\.pull_request\.base\.sha\s*\|\|/.test(wf) || /github\.event\.before\s*\|\|/.test(wf)) {
    issues.push('book-pages.yml: translation diff base must not inline-fallback across events');
  }
  return issues;
}

export function validateWiring({ rootDir, version, evidenceInputs = null }) {
  const issues = [];
  const pkgPath = path.join(rootDir, 'book/package.json');
  const configPath = path.join(rootDir, 'book/docusaurus.config.js');
  const bookWorkflowPath = path.join(rootDir, '.github/workflows/book-pages.yml');
  const tier1Path = path.join(rootDir, '.github/workflows/tier1-linalg-traits.yml');
  if (!fs.existsSync(pkgPath)) issues.push('book/package.json is missing');
  else {
    const pkg = JSON.parse(fs.readFileSync(pkgPath, 'utf8'));
    const expected = {
      'docs:generate': 'node docs-harness/generate.mjs',
      'docs:check': 'node docs-harness/generate.mjs --check',
      'docs:test': 'node --test docs-harness/test/*.test.mjs',
      'docs:translations': 'node docs-harness/check-translations.mjs',
      'docs:release': 'node docs-harness/check-release.mjs',
    };
    for (const [key, value] of Object.entries(expected)) {
      if (pkg.scripts?.[key] !== value) {
        issues.push(`book/package.json: script ${key} must be ${JSON.stringify(value)}, found ${JSON.stringify(pkg.scripts?.[key])}`);
      }
    }
  }
  if (!fs.existsSync(configPath)) issues.push('book/docusaurus.config.js is missing');
  else {
    const config = fs.readFileSync(configPath, 'utf8');
    if (!config.includes('workspace-release.mjs')) issues.push('docusaurus.config.js: must import release identity from docs-harness/workspace-release.mjs');
    if (!config.includes('getReleaseState')) issues.push('docusaurus.config.js: must call getReleaseState');
    if (/\/latest(?:\/|["'\s]|$)/.test(config)) issues.push('docusaurus.config.js: must not contain /latest links');
    for (const crate of ['rstsr', 'rstsr-core', 'rstsr-openblas']) {
      if (!config.includes(`'${crate}'`) && !config.includes(`"${crate}"`)) {
        issues.push(`docusaurus.config.js: missing exact-version docs.rs target for ${crate}`);
      }
    }
    if (!config.includes('announcementBar')) issues.push('docusaurus.config.js: missing release-aware announcement bar');
    if (!config.includes('isReleaseTag')) issues.push('docusaurus.config.js: announcement bar must use release tag state');
    if (!config.includes('DOCUSAURUS_CURRENT_LOCALE')) issues.push('docusaurus.config.js: announcements must localize with DOCUSAURUS_CURRENT_LOCALE');
    if (!/routeBasePath:\s*'docs'/.test(config)) issues.push("docusaurus.config.js: user docs must keep routeBasePath 'docs' (generated links use /docs/...)");
    if (config.includes(version) && !/getReleaseState|readWorkspaceVersion/.test(config)) {
      issues.push('docusaurus.config.js: hardcodes the workspace version without deriving it');
    }
  }
  if (!fs.existsSync(bookWorkflowPath)) issues.push('.github/workflows/book-pages.yml is missing');
  else {
    const wf = fs.readFileSync(bookWorkflowPath, 'utf8');
    for (const token of ['npm run docs:check', 'npm run docs:test', 'npm run docs:translations -- --base', 'npm ci', 'npm run build', 'fetch-depth: 0', 'workflow_dispatch', 'pull_request']) {
      if (!wf.includes(token)) issues.push(`book-pages.yml: missing ${JSON.stringify(token)}`);
    }
    issues.push(...bookWorkflowTranslationBaseIssues(wf));
    issues.push(...bookWorkflowPathIssues(wf, evidenceInputs ?? evidenceInputsFromRoot(rootDir)));
    if (!/branches:\s*[\s\S]*?-\s*main/.test(wf)) issues.push('book-pages.yml: must trigger on push to main');
    if (!wf.includes('if: github.event_name == \'push\' && github.ref == \'refs/heads/main\'')) {
      issues.push('book-pages.yml: deploy steps must be gated to push on main');
    }
    if (!wf.includes('adr') || !/symlink/i.test(wf)) issues.push('book-pages.yml: must retain the ADR symlink check');
    if (/on:\s*[\s\S]*?pull_request_target/.test(wf)) issues.push('book-pages.yml: must not use pull_request_target');
  }
  if (fs.existsSync(tier1Path)) {
    const wf = fs.readFileSync(tier1Path, 'utf8');
    for (const token of [
      'RSTSR_DEV=1 cargo test -p rstsr-linalg-traits --test "*" --release --features="faer" -- --test-threads=1',
      'RSTSR_DEV=1 cargo test -p rstsr-linalg-traits --doc --release --features faer -- --test-threads=1',
      'ubuntu-24.04',
      'libopenblas-openmp-dev',
    ]) {
      if (!wf.includes(token)) issues.push(`tier1-linalg-traits.yml: missing ${JSON.stringify(token)}`);
    }
    const testCommands = [...wf.matchAll(/^\s*run:\s*(.*cargo test.*)$/gm)].map((m) => m[1]);
    for (const cmd of testCommands) {
      if (!cmd.includes('--test-threads=1')) issues.push(`tier1-linalg-traits.yml: cargo test command lacks --test-threads=1: ${cmd}`);
      if (!cmd.includes('RSTSR_DEV=1')) issues.push(`tier1-linalg-traits.yml: cargo test command lacks RSTSR_DEV=1: ${cmd}`);
    }
  } else {
    issues.push('.github/workflows/tier1-linalg-traits.yml is missing');
  }
  return issues;
}

// ---------- Generated output validation ----------

function extractMarkedBlock(text) {
  const begin = text.indexOf('<!-- BEGIN GENERATED: device-support -->');
  const end = text.indexOf('<!-- END GENERATED: device-support -->');
  if (begin === -1 || end === -1 || end < begin) return null;
  return text.slice(begin + '<!-- BEGIN GENERATED: device-support -->'.length, end).trim();
}

function tableLines(block) {
  return block.split('\n').filter((line) => line.trim().startsWith('|'));
}

function splitMarkdownRow(line) {
  const trimmed = line.trim().replace(/^\|/, '').replace(/\|$/, '');
  return trimmed.split('|').map((cell) => cell.trim());
}

const SUMMARY_STATUS_VALUES = new Set(STATUS_ORDER);
const SUMMARY_VERIFICATION_VALUES = new Set(VERIFICATION_ORDER);
const SUMMARY_FORM_KEY_RE = /\b(?:eigh|eigvalsh)\.(?:standard|generalized|builder|mutable)\b/;
const SUMMARY_EVIDENCE_ID_RE = /\b(?:source|test|ci|manual)\.[a-z][a-z0-9-]*\b/;
const SUMMARY_BACKTICKED_TOKEN_RE = /`(?:implemented|conditional|not implemented|not applicable|runtime-CI|runtime-manual|host-CI-only|compile-only|not verified)`/;

function summaryPlainCell(value) {
  return typeof value === 'string' && !/[`\[\]<>]/.test(value);
}

function validateSummaryTableFor(model, api, table, issues, label) {
  const t = model.t.en;
  const headers = summaryTableHeaders(t);
  if (JSON.stringify(table.headers) !== JSON.stringify(headers)) {
    issues.push(`${label}: summary table header must be ${headers.join(' | ')} (no Route, Form key, Device class, or Conditions column)`);
  }
  for (const header of table.headers) {
    if (/^(?:Route|Form key|Device class|Conditions)$/i.test(header)) {
      issues.push(`${label}: summary table must not carry a ${header} column`);
    }
  }
  const rows = summaryRows(model, api);
  if (table.rows.length !== rows.length) {
    issues.push(`${label}: summary table must have ${rows.length} rows (one per public class), found ${table.rows.length}`);
  }
  const expectedRows = rows.map((row) => [`[${row.label}](${row.detailUrl})`, row.formsLabel, row.status, row.verification]);
  compareRows(`${label} (summary table)`, table.rows, expectedRows, issues);
  table.rows.forEach((row, index) => {
    if (row.length !== 4) {
      issues.push(`${label}: summary row ${index + 1} must have 4 cells; each public class needs exactly one row`);
      return;
    }
    const [device, forms, status, verification] = row;
    const expectedRow = rows[index];
    if (expectedRow) {
      if (device !== `[${expectedRow.label}](${expectedRow.detailUrl})`) {
        issues.push(`${label}: row ${index + 1} Device cell must be the single link [${expectedRow.label}](class detail page) with no extra text`);
      }
      if (expectedRow.className === 'CPU BLAS' && device !== `[CPU BLAS](${expectedRow.detailUrl})`) {
        issues.push(`${label}: CPU BLAS row Device cell must contain only CPU BLAS`);
      }
    }
    if (!summaryPlainCell(forms)) issues.push(`${label}: row ${index + 1} Available forms cell must be human-readable plain text`);
    if (!summaryPlainCell(status)) issues.push(`${label}: row ${index + 1} Status cell must be plain text (no code span, link, or HTML)`);
    if (!summaryPlainCell(verification)) issues.push(`${label}: row ${index + 1} Verification cell must be plain text (no code span, link, or HTML)`);
    if (!SUMMARY_STATUS_VALUES.has(status)) issues.push(`${label}: row ${index + 1} status ${JSON.stringify(status)} is not in the closed status vocabulary`);
    if (!SUMMARY_VERIFICATION_VALUES.has(verification)) {
      issues.push(`${label}: row ${index + 1} verification ${JSON.stringify(verification)} is not in the closed verification vocabulary`);
    }
    if (SUMMARY_FORM_KEY_RE.test(row.join(' '))) issues.push(`${label}: summary table must use human-readable forms, not form-key × device keys`);
  });

  // Caller-facing contract per public class, derived from the ledger.
  const allForms = formsForApi(model, api).map((form) => form.id);
  const faerAvailable = api === 'eigh' ? ['eigh.standard', 'eigh.generalized'] : ['eigvalsh.standard.2d', 'eigvalsh.standard.stacked'];
  const contracts = [
    ['Serial', [], 'not implemented', 'not verified'],
    ['Faer', faerAvailable, 'implemented', 'runtime-CI'],
    ['CPU BLAS', allForms, 'implemented', 'runtime-CI'],
    ['CUDA', allForms, 'conditional', 'runtime-manual'],
    ['HIP', allForms, 'conditional', 'runtime-manual'],
  ];
  for (const [className, expectedAvailable, expectedStatus, expectedVerification] of contracts) {
    const row = rows.find((item) => item.className === className);
    if (!row) {
      issues.push(`${label}: summary rows are missing public class ${className}`);
      continue;
    }
    if (JSON.stringify(row.availableForms) !== JSON.stringify(expectedAvailable)) {
      issues.push(`${label}: ${className} available forms must be ${expectedAvailable.join(', ') || 'none'} from the ledger, found ${row.availableForms.join(', ') || 'none'}`);
    }
    if (row.status !== expectedStatus) issues.push(`${label}: ${className} status must be ${expectedStatus}, found ${row.status}`);
    if (row.verification !== expectedVerification) issues.push(`${label}: ${className} verification must be ${expectedVerification}, found ${row.verification}`);
    const actualRow = table.rows[rows.indexOf(row)];
    if (!actualRow) continue;
    const cell = actualRow[1] ?? '';
    if (className === 'Serial' && (row.formsKey !== 'none' || !/^none$/i.test(cell))) {
      issues.push(`${label}: Serial row must state no available forms (none)`);
    }
    if (className === 'Faer' && api === 'eigh' && /\b(mutable|builder)\b/i.test(cell)) {
      issues.push(`${label}: Faer eigh available forms must not imply mutable or builder support`);
    }
    if (className === 'Faer' && api === 'eigvalsh' && /\b(generalized|mutable|builder)\b/i.test(cell)) {
      issues.push(`${label}: Faer eigvalsh available forms must not imply generalized, mutable, or builder support`);
    }
    if (className === 'CPU BLAS' && api === 'eigvalsh') {
      if (!/\bKML\b/.test(cell) || !/(excluded|no stacked)/i.test(cell)) {
        issues.push(`${label}: CPU BLAS eigvalsh available forms must explicitly exclude the KML stacked forms`);
      }
    }
    if (className === 'CPU BLAS' && api === 'eigh' && /\bKML\b/.test(cell)) {
      issues.push(`${label}: CPU BLAS eigh available forms must not single out KML (all four eigh forms are implemented)`);
    }
  }
}

function validateSummaryNoteShape(notes, issues, label) {
  if (notes.length !== 4) issues.push(`${label}: expected exactly 4 short notes, found ${notes.length}`);
  if (new Set(notes).size !== notes.length) issues.push(`${label}: summary notes must not repeat the same text`);
  for (const [index, note] of notes.entries()) {
    if (note.includes('\n')) issues.push(`${label}: note ${index + 1} must be a single concise paragraph`);
    if (note.length > 520) issues.push(`${label}: note ${index + 1} is too long for a short summary note (${note.length} chars > 520)`);
    if (SUMMARY_BACKTICKED_TOKEN_RE.test(note)) issues.push(`${label}: note ${index + 1} must keep status/verification tokens as plain text`);
  }
}

function validateApiSummaryNotes(model, api, notes, issues, label) {
  const t = model.t.en;
  const expected = summaryApiNotes(model, api);
  validateSummaryNoteShape(notes, issues, label);
  if (JSON.stringify(notes) !== JSON.stringify(expected)) issues.push(`${label}: summary notes must match the locale-backed note set (no extra boilerplate)`);
  const [faer = '', cpu = '', gpu = '', endpoint = ''] = notes;
  if (!/not implemented/.test(faer) || !/runtime-CI/.test(faer)) issues.push(`${label}: Faer note must state what is not implemented and runtime-CI verification`);
  if (api === 'eigh') {
    if (!/\bmutable\b/.test(faer) || !/\bbuilder\b/.test(faer)) issues.push(`${label}: Faer eigh note must mention the omitted mutable form and builder`);
  } else {
    if (!/\bgeneralized\b/i.test(faer) || !/\bbuilder\b/i.test(faer)) issues.push(`${label}: Faer eigvalsh note must mention the omitted generalized forms and builder`);
    if (!/read-only/.test(faer) || !/\bowned\b/.test(faer) || !/mutable views?/.test(faer) || !/(?:do not|does not|not) accept mutable views?/.test(faer)) {
      issues.push(`${label}: Faer eigvalsh note must state that standard forms accept read-only/owned inputs and do not accept mutable views`);
    }
  }
  for (const token of ['runtime-CI', 'OpenBLAS', 'Accelerate', 'compile-only', 'MKL', 'BLIS', 'AOCL', 'KML']) {
    if (!cpu.includes(token)) issues.push(`${label}: CPU BLAS note missing ${token}`);
  }
  if (/(?:builder (?:forms? )?(?:are|is) not executed|does not execute builder|builder (?:sets|defaults)[^\n]*eigvals_only)/i.test(cpu)) {
    issues.push(`${label}: CPU BLAS note must not misstate KML builder execution or caller-set eigvals_only`);
  }
  if (cpu.includes('eigvals_only') && !/(?:caller-set|caller must set|requires caller)[^\n]*eigvals_only/.test(cpu)) {
    issues.push(`${label}: CPU BLAS note must state that the caller sets eigvals_only for the KML builder`);
  }
  if (!cpu.includes(`[CPU BLAS](${model.urls.book(`${indexPath()}/cpu-blas`)})`)) {
    issues.push(`${label}: CPU BLAS note must link the CPU BLAS detail page`);
  }
  if (api === 'eigvalsh') {
    for (const token of ['stacked', 'not implemented', 'not verified', 'InvalidLayout', 'eigvals_only', 'discard']) {
      if (!cpu.includes(token)) issues.push(`${label}: CPU BLAS eigvalsh note missing KML exception fact ${token}`);
    }
  } else {
    for (const token of ['InvalidLayout', 'eigvals_only', 'stacked']) {
      if (cpu.includes(token)) issues.push(`${label}: CPU BLAS eigh note must not carry eigvalsh/KML-stacked exception detail (${token})`);
    }
  }
  for (const token of ['CUDA', 'HIP', 'cuSOLVER', 'hipSOLVER', '2-D', 'evd/gvd', 'sygvd', 'Xsygvd', 'runtime-manual', 'host-CI-only', 'compile-only']) {
    if (!gpu.includes(token)) issues.push(`${label}: CUDA/HIP note missing ${token}`);
  }
  for (const token of ['DeviceCudaPinned', 'DeviceHipPinned', 'not applicable', 'never not implemented', api]) {
    if (!endpoint.includes(token)) issues.push(`${label}: transfer-endpoint note missing ${token}`);
  }
}

function validateFacadeSummaryNotes(model, notes, issues, label) {
  const expected = summaryFacadeNotes(model);
  validateSummaryNoteShape(notes, issues, label);
  if (JSON.stringify(notes) !== JSON.stringify(expected)) issues.push(`${label}: shared notes must match the locale-backed note set (no extra boilerplate)`);
  const [faer = '', cpu = '', gpu = '', endpoint = ''] = notes;
  for (const token of ['eigh', 'eigvalsh', 'standard', 'generalized', '2-D', 'stacked', 'mutable', 'builder', 'read-only', 'owned', 'mutable views', 'not implemented', 'runtime-CI']) {
    if (!faer.includes(token)) issues.push(`${label}: shared Faer note missing ${token}`);
  }
  if (!/read-only/.test(faer) || !/\bowned\b/.test(faer) || !/(?:do not|does not|not) accept mutable views?/.test(faer)) {
    issues.push(`${label}: shared Faer note must state that eigvalsh standard forms accept read-only/owned inputs and do not accept mutable views`);
  }
  for (const token of ['runtime-CI', 'OpenBLAS', 'Accelerate', 'compile-only', 'MKL', 'BLIS', 'AOCL', 'KML', 'eigh', 'eigvalsh', 'all eigh forms', 'stacked eigvalsh', 'not implemented', 'not verified', 'InvalidLayout', 'eigvals_only', 'discard']) {
    if (!cpu.includes(token)) issues.push(`${label}: shared CPU BLAS note missing ${token}`);
  }
  if (/(?:builder (?:forms? )?(?:are|is) not executed|does not execute builder|builder (?:sets|defaults)[^\n]*eigvals_only)/i.test(cpu)) {
    issues.push(`${label}: shared CPU BLAS note must not misstate KML builder execution or caller-set eigvals_only`);
  }
  if (!/(?:caller-set|caller must set|requires caller)[^\n]*eigvals_only/.test(cpu)) {
    issues.push(`${label}: shared CPU BLAS note must state that the caller sets eigvals_only for the KML builder`);
  }
  if (!cpu.includes(`[CPU BLAS](${model.urls.book(`${indexPath()}/cpu-blas`)})`)) {
    issues.push(`${label}: shared CPU BLAS note must link the CPU BLAS detail page`);
  }
  for (const token of ['CUDA', 'HIP', 'cuSOLVER', 'hipSOLVER', '2-D', 'evd/gvd', 'sygvd', 'Xsygvd', 'runtime-manual', 'host-CI-only', 'compile-only']) {
    if (!gpu.includes(token)) issues.push(`${label}: shared CUDA/HIP note missing ${token}`);
  }
  for (const token of ['DeviceCudaPinned', 'DeviceHipPinned', 'eigh', 'eigvalsh', 'not applicable', 'never not implemented']) {
    if (!endpoint.includes(token)) issues.push(`${label}: shared transfer-endpoint note missing ${token}`);
  }
}

function summaryLinkTargets(text) {
  return [...text.matchAll(/\]\(([^)\s]+)\)/g)].map((m) => m[1]);
}

function validateSummaryLinks(model, text, issues, label, { allowDocsRs = false } = {}) {
  const allowed = new Set([
    model.urls.book(indexPath()),
    model.urls.json,
    model.urls.book(`${indexPath()}/cpu-blas`),
    ...model.classes.map((cls) => model.urls.book(`${indexPath()}/${cls.page_slug}`)),
  ]);
  if (allowDocsRs) for (const api of ['eigh', 'eigvalsh']) allowed.add(model.urls.api(api));
  for (const target of summaryLinkTargets(text)) {
    if (!target.startsWith('https://')) issues.push(`${label}: summary links must be absolute public URLs, found ${target}`);
    if (target.includes('/latest')) issues.push(`${label}: summary links must not use /latest: ${target}`);
    if (!allowed.has(target)) issues.push(`${label}: unexpected summary link target ${target}`);
  }
  for (const target of allowed) {
    if (!text.includes(`](${target})`)) issues.push(`${label}: missing expected summary link ${target}`);
  }
}

function validateSummaryForbiddenDetail(text, issues, label, { facade = false } = {}) {
  const forbidden = [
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
    'Snapshot:',
    'snapshot date',
    'source commit',
    'reviewed: partial',
    'Completeness:',
    'completeness:',
    '99 records',
    '35 entries',
    'entries (',
    'a-Revomech',
    'MSI',
    '--test-threads=1',
    'test_linalg_entries',
    'test_eigh_manifest',
    'manual.cuda',
    'manual.hip',
    'source.serial',
    'source.cuda',
    'source.hip',
  ];
  if (facade) {
    forbidden.push(
      'Device register',
      'Concrete device',
      'Function and device index',
      'Known gaps',
      'Manual evidence',
      'Snapshot and scope',
      'Review and data',
      'Register notes',
      'Evidence summary',
    );
  }
  for (const token of forbidden) {
    if (text.includes(token)) issues.push(`${label}: summary must not repeat detailed boilerplate (${JSON.stringify(token)})`);
  }
  if (SUMMARY_FORM_KEY_RE.test(text)) issues.push(`${label}: summary must not expand form-key rows`);
  if (SUMMARY_EVIDENCE_ID_RE.test(text)) issues.push(`${label}: summary must not repeat evidence IDs`);
  if (SUMMARY_BACKTICKED_TOKEN_RE.test(text)) issues.push(`${label}: status/verification tokens must be plain text, not code spans`);
}

export function validateApiBlockText(model, api, text) {
  const issues = [];
  const t = model.t.en;
  const label = API_DOC_PATHS[api];
  const block = extractMarkedBlock(text);
  if (!block) {
    issues.push(`${label}: generated device-support markers are missing or malformed`);
    return issues;
  }
  if (block.length > 3000) issues.push(`${label}: generated summary block is too long (${block.length} chars > 3000); keep it concise and link details`);
  const intro = summaryApiIntro(model, api);
  const expectedNotes = summaryApiNotes(model, api);
  const headings = parseMarkdownHeadings(block);
  if (headings.length !== 1 || headings[0].level !== 1 || headings[0].title !== t('api.heading') || headings[0].line !== 1) {
    issues.push(`${label}: block must contain only the # ${t('api.heading')} heading, followed by the availability line, one table, and notes`);
  }
  if (!block.includes(intro)) issues.push(`${label}: one short caller-facing availability line is missing or out of date`);
  if (block.split(intro).length - 1 !== 1) issues.push(`${label}: availability line must appear exactly once`);
  const tables = parseMarkdownTables(block);
  if (tables.length !== 1) issues.push(`${label}: summary block must contain exactly one compact five-row table, found ${tables.length}`);
  const table = tables[0];
  if (table) {
    validateSummaryTableFor(model, api, table, issues, label);
    const lines = block.split(/\r?\n/);
    const before = lines.slice(0, table.line - 1).filter((line) => line.trim());
    if (JSON.stringify(before) !== JSON.stringify([`# ${t('api.heading')}`, intro])) {
      issues.push(`${label}: block must be heading, availability line, then the summary table with no extra prose or captions`);
    }
    const after = lines.slice(table.line + 1 + table.rows.length).filter((line) => line.trim());
    const expectedBullets = expectedNotes.map((note) => `- ${note}`);
    if (JSON.stringify(after) !== JSON.stringify(expectedBullets)) {
      issues.push(`${label}: summary table must be followed directly by exactly four short notes and nothing else`);
    }
  }
  const notes = block
    .split(/\r?\n/)
    .filter((line) => /^- /.test(line))
    .map((line) => line.slice(2));
  validateApiSummaryNotes(model, api, notes, issues, label);
  validateSummaryForbiddenDetail(block, issues, label);
  if (api === 'eigh' && /\beigvalsh\b/.test(block)) issues.push(`${label}: eigh summary block must not mention eigvalsh-specific detail`);
  if (api === 'eigvalsh' && !/\bstacked\b/.test(block)) issues.push(`${label}: eigvalsh summary block must state the KML stacked exception`);
  if (/\bsnapshot\b/i.test(block)) issues.push(`${label}: summary must not repeat snapshot metadata; docs.rs supplies version context`);
  if (/\breviewed\b/i.test(block)) issues.push(`${label}: summary must not repeat reviewed state; provenance stays on book detail pages and capabilities.json`);
  if (/\bcompleteness\b/i.test(block)) issues.push(`${label}: summary must not repeat completeness metadata; the linked book detail pages and capabilities.json carry it`);
  if (block.includes(model.snap.date)) issues.push(`${label}: summary must not repeat the snapshot date; provenance stays on book detail pages and capabilities.json`);
  if (block.includes(model.snap.source_commit)) issues.push(`${label}: summary must not repeat the source commit; provenance stays on book detail pages and capabilities.json`);
  if (block.includes(model.snap.source_commit.slice(0, 8))) issues.push(`${label}: summary must not repeat a snapshot commit prefix; provenance stays on book detail pages and capabilities.json`);
  for (const ev of model.evidence.filter((entry) => entry.type === 'manual')) {
    if (block.includes(ev.commit) || block.includes(ev.commit.slice(0, 8))) {
      issues.push(`${label}: summary must not repeat manual evidence commit ${ev.id}; provenance stays on book detail pages and capabilities.json`);
    }
  }
  if (/\b[0-9a-f]{40}\b/.test(block)) issues.push(`${label}: summary must not carry commit hashes; provenance stays on book detail pages and capabilities.json`);
  if (block.includes(model.version)) issues.push(`${label}: summary must not repeat the snapshot version; docs.rs supplies version context`);
  validateSummaryLinks(model, block, issues, label);
  issues.push(...markdownHtmlIssues(label, block));
  issues.push(...exactDocsVersionIssues(label, text, model.version));
  issues.push(...scratchPathIssues(label, text));
  return issues;
}

export function authoredDriverScopeIssues(label, text) {
  const issues = [];
  if (!text.includes('CUDA/HIP builders accept only `evd`/`gvd`')) {
    issues.push(`${label}: API doc notes must qualify that CUDA/HIP builders accept only evd/gvd`);
  }
  if (/RSTSR's default driver is `evd`/.test(text) && !text.includes("On the CPU BLAS devices, RSTSR's default driver is `evd`")) {
    issues.push(`${label}: API doc notes must scope the evd/gvd default and ev/gv drivers to CPU BLAS`);
  }
  return issues;
}

export function validateFacadePageText(model, text) {
  const issues = [];
  const t = model.t.en;
  const label = FACADE_DOC_PATH;
  if (text.length > 5200) issues.push(`${label}: facade summary page is too long (${text.length} chars > 5200); keep it concise and link details`);
  const intro = summaryFacadeIntro(model);
  const links = summaryLinks(model);
  const expectedNotes = summaryFacadeNotes(model);
  const headings = parseMarkdownHeadings(text);
  const expectedHeadings = [
    { level: 1, title: t('api.heading') },
    { level: 2, title: summaryFacadeHeadingMd(model, 'eigh') },
    { level: 2, title: summaryFacadeHeadingMd(model, 'eigvalsh') },
  ];
  if (JSON.stringify(headings.map((h) => ({ level: h.level, title: h.title }))) !== JSON.stringify(expectedHeadings)) {
    issues.push(`${label}: page must be # ${t('api.heading')} followed by linked ## eigh and ## eigvalsh API-anchor headings`);
  }
  if (!text.includes(intro)) issues.push(`${label}: feature-independent availability statement is missing or out of date`);
  if (text.split(intro).length - 1 !== 1) issues.push(`${label}: feature-independent statement must appear exactly once`);
  const tables = parseMarkdownTables(text);
  if (tables.length !== 2) {
    issues.push(`${label}: facade must contain exactly two summary tables (eigh and eigvalsh), found ${tables.length}`);
  } else {
    validateSummaryTableFor(model, 'eigh', tables[0], issues, label);
    validateSummaryTableFor(model, 'eigvalsh', tables[1], issues, label);
  }
  const expectedLines = [
    `# ${t('api.heading')}`,
    intro,
    `## ${summaryFacadeHeadingMd(model, 'eigh')}`,
    ...summaryTableMd(model, 'eigh').split('\n'),
    `## ${summaryFacadeHeadingMd(model, 'eigvalsh')}`,
    ...summaryTableMd(model, 'eigvalsh').split('\n'),
    ...expectedNotes.map((note) => `- ${note}`),
    links,
  ].map((line) => line.trim());
  const actualLines = text
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
  if (JSON.stringify(actualLines) !== JSON.stringify(expectedLines)) {
    issues.push(`${label}: facade structure must be heading, feature-independent statement, linked eigh table, linked eigvalsh table, four shared notes, then book/JSON links, with no other sections`);
  }
  const notes = text
    .split(/\r?\n/)
    .filter((line) => /^- /.test(line))
    .map((line) => line.slice(2));
  validateFacadeSummaryNotes(model, notes, issues, label);
  validateSummaryForbiddenDetail(text, issues, label, { facade: true });
  if (/\bsnapshot\b/i.test(text)) issues.push(`${label}: summary must not repeat snapshot metadata; docs.rs supplies version context`);
  if (/\breviewed\b/i.test(text)) issues.push(`${label}: summary must not repeat reviewed state; provenance stays on book detail pages and capabilities.json`);
  if (/\bcompleteness\b/i.test(text)) issues.push(`${label}: summary must not repeat completeness metadata; the linked book detail pages and capabilities.json carry it`);
  if (text.includes(model.snap.date)) issues.push(`${label}: summary must not repeat the snapshot date; provenance stays on book detail pages and capabilities.json`);
  if (text.includes(model.snap.source_commit)) issues.push(`${label}: summary must not repeat the source commit; provenance stays on book detail pages and capabilities.json`);
  if (text.includes(model.snap.source_commit.slice(0, 8))) issues.push(`${label}: summary must not repeat a snapshot commit prefix; provenance stays on book detail pages and capabilities.json`);
  for (const ev of model.evidence.filter((entry) => entry.type === 'manual')) {
    if (text.includes(ev.commit) || text.includes(ev.commit.slice(0, 8))) {
      issues.push(`${label}: summary must not repeat manual evidence commit ${ev.id}; provenance stays on book detail pages and capabilities.json`);
    }
  }
  if (/\b[0-9a-f]{40}\b/.test(text)) issues.push(`${label}: summary must not carry commit hashes; provenance stays on book detail pages and capabilities.json`);
  const textWithoutApiLinks = text.replace(/\]\(https:\/\/docs\.rs\/[^)]+\)/g, ']()');
  if (textWithoutApiLinks.includes(model.version)) issues.push(`${label}: summary must not repeat the snapshot version outside exact-version API anchor links; docs.rs supplies version context`);
  validateSummaryLinks(model, text, issues, label, { allowDocsRs: true });
  for (const target of summaryLinkTargets(text).filter((link) => link.startsWith('https://docs.rs/'))) {
    if (!target.includes(`/${model.version}/`)) issues.push(`${label}: API anchor link must use exact version ${model.version}: ${target}`);
  }
  if (/<Link\b|useBaseUrl|\{#|^\s*import\s/m.test(text)) issues.push(`${label}: facade page must be plain Markdown (no MDX/JSX)`);
  if (/<[A-Za-z][^>]*>/.test(text.replace(/`[^`\n]*`/g, ''))) issues.push(`${label}: facade page must be plain Markdown without HTML tags`);
  issues.push(...exactDocsVersionIssues(label, text, model.version));
  issues.push(...scratchPathIssues(label, text));
  return issues;
}

// ---------- Markdown-first generated page validation ----------

const HTML_TAG_RE = /<\/?[A-Za-z][A-Za-z0-9-]*(?:\s[^<>]*?)?\/?>/g;
const BACKEND_SHORT = {
  DeviceOpenBLAS: 'OpenBLAS',
  DeviceMKL: 'MKL',
  DeviceBLIS: 'BLIS',
  DeviceAOCL: 'AOCL',
  DeviceKML: 'KML',
  DeviceAccelerate: 'Accelerate',
};
const EVIDENCE_HEADING_KEYS = {
  source: 'evidence_source_heading',
  test: 'evidence_test_heading',
  ci: 'evidence_ci_heading',
  manual: 'evidence_manual_heading',
};

function mdCodeToken(value) {
  return `\`${value}\``;
}

export function stripMarkdownCode(text) {
  return String(text).replace(/```[\s\S]*?```/g, '').replace(/`[^`\n]*`/g, '');
}

// Generated book pages are Markdown-first: HTML/JSX is only allowed when truly
// unavoidable, and no page currently needs it. Code spans are excluded so
// generic syntax or comparison signs inside Rust snippets do not trip the scan.
export function markdownHtmlIssues(label, text) {
  const issues = [];
  const raw = stripMarkdownCode(text).replace(/\{#[a-z0-9-]+\}/g, '');
  for (const match of raw.matchAll(HTML_TAG_RE)) {
    issues.push(`${label}: generated MDX must be Markdown-first; found HTML/JSX tag ${match[0]}`);
  }
  if (/^\s*import\s+/m.test(raw)) issues.push(`${label}: generated MDX must not contain import statements`);
  if (/\buseBaseUrl\b/.test(raw)) issues.push(`${label}: generated MDX must not use useBaseUrl`);
  if (/\b(?:className|style)\s*=|\bdata-[a-z0-9-]+\s*=/.test(raw)) {
    issues.push(`${label}: generated MDX must not carry JSX attributes (className/style/data-*)`);
  }
  for (const match of raw.matchAll(/\{[^{}\n]+\}/g)) {
    issues.push(`${label}: unresolved MDX expression ${match[0]}`);
  }
  return issues;
}

export function splitMdRow(line) {
  const trimmed = line.trim().replace(/^\|/, '').replace(/\|$/, '');
  const cells = [];
  let current = '';
  for (let i = 0; i < trimmed.length; i += 1) {
    const ch = trimmed[i];
    if (ch === '\\' && trimmed[i + 1] === '|') {
      current += '|';
      i += 1;
    } else if (ch === '|') {
      cells.push(current.trim());
      current = '';
    } else {
      current += ch;
    }
  }
  cells.push(current.trim());
  return cells;
}

export function parseMarkdownTables(text) {
  const lines = String(text).split(/\r?\n/);
  const isRow = (line) => /^\|.*\|$/.test(line.trim());
  const isSeparator = (line) => {
    if (!isRow(line)) return false;
    const cells = splitMdRow(line);
    return cells.length > 0 && cells.every((cell) => /^:?-{3,}:?$/.test(cell));
  };
  const tables = [];
  for (let i = 0; i < lines.length - 2; i += 1) {
    if (!isRow(lines[i]) || !isSeparator(lines[i + 1])) continue;
    const headers = splitMdRow(lines[i]);
    const rows = [];
    let j = i + 2;
    while (j < lines.length && isRow(lines[j])) {
      rows.push(splitMdRow(lines[j]));
      j += 1;
    }
    tables.push({ line: i + 1, headers, rows });
    i = j - 1;
  }
  return tables;
}

export function parseMarkdownHeadings(text) {
  const lines = String(text).split(/\r?\n/);
  const headings = [];
  let fenced = false;
  lines.forEach((line, index) => {
    if (/^```/.test(line)) {
      fenced = !fenced;
      return;
    }
    if (fenced) return;
    const match = line.match(/^(#{1,6})\s+(.+?)\s*$/);
    if (!match) return;
    const anchorMatch = match[2].match(/\{#([a-z0-9-]+)\}\s*$/);
    headings.push({
      level: match[1].length,
      title: match[2].replace(/\s*\{#[a-z0-9-]+\}\s*$/, ''),
      anchor: anchorMatch ? anchorMatch[1] : null,
      line: index + 1,
    });
  });
  return headings;
}

export function markdownLinkTargets(text) {
  const targets = [];
  for (const match of String(text).matchAll(/\]\(([^)\s]+)\)/g)) targets.push(match[1]);
  return targets;
}

export function markdownCodeTokens(text) {
  const tokens = [];
  for (const match of String(text).matchAll(/`([^`\n]+)`/g)) tokens.push(match[1]);
  return tokens;
}

export function markdownPlainCell(cell) {
  return String(cell)
    .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
    .replace(/`([^`]+)`/g, '$1')
    .replace(/\*\*([^*]+)\*\*/g, '$1')
    .trim();
}

function sectionSlice(text, anchor) {
  const lines = String(text).split(/\r?\n/);
  const headings = parseMarkdownHeadings(text);
  const heading = headings.find((h) => h.anchor === anchor);
  if (!heading) return null;
  let end = lines.length;
  for (const next of headings) {
    if (next.line > heading.line && next.level <= heading.level) {
      end = next.line - 1;
      break;
    }
  }
  return lines.slice(heading.line - 1, end).join('\n');
}

function tableInSection(text, anchor) {
  const slice = sectionSlice(text, anchor);
  if (slice === null) return null;
  return parseMarkdownTables(slice)[0] ?? null;
}

function tablesWithCaptions(text) {
  const lines = String(text).split(/\r?\n/);
  return parseMarkdownTables(text).map((table) => {
    let i = table.line - 2;
    while (i >= 0 && !lines[i].trim()) i -= 1;
    return { ...table, caption: i >= 0 ? lines[i].trim() : '' };
  });
}

function tableKeys(table) {
  return table.rows.map((row) => markdownPlainCell(row[0]));
}

function compareRows(label, actual, expected, issues) {
  if (actual.length !== expected.length) {
    issues.push(`${label}: expected ${expected.length} rows, found ${actual.length}`);
    return;
  }
  expected.forEach((expectedRow, index) => {
    const actualRow = actual[index];
    if (actualRow.length !== expectedRow.length) {
      issues.push(`${label}: row ${index + 1} has ${actualRow.length} cells, expected ${expectedRow.length}`);
      return;
    }
    expectedRow.forEach((cell, cellIndex) => {
      if (actualRow[cellIndex] !== cell) {
        issues.push(`${label}: row ${index + 1} column ${cellIndex + 1} must be ${JSON.stringify(cell)}, found ${JSON.stringify(actualRow[cellIndex])}`);
      }
    });
  });
}

function expectedFeaturesCell(device, t) {
  return device.features
    .map((f) => {
      const feats = f.features.length ? f.features.map(mdCodeToken).join(', ') : t('features.none');
      return `${mdCodeToken(f.crate)}: ${feats}`;
    })
    .join('; ');
}

function pageVars(model, t, page) {
  return {
    version: model.version,
    series: model.series,
    date: model.snap.date,
    commit: model.snap.source_commit,
    commit_short: model.snap.source_commit.slice(0, 8),
    numpy: model.snap.reference_pins.numpy,
    array_api: model.snap.reference_pins.array_api,
    forms: model.forms.length,
    devices: model.devices.length,
    records: model.records.length,
    outside: t('index.outside_scope_text'),
    book_link: page === 'index' ? './device-support' : '../device-support',
    json_link: 'pathname:///data/capabilities.json',
    cpu_blas_link: page === 'index' ? './device-support/cpu-blas' : './cpu-blas',
  };
}

export function validateBookPageText(model, locale, pathName, text) {
  const issues = [];
  const t = model.t[locale];
  const fm = parseFrontMatter(text);
  if (!fm) {
    issues.push(`${pathName}: missing YAML front matter`);
  } else {
    if (typeof fm.slug !== 'string' || !fm.slug.startsWith('/reference/device-support')) {
      issues.push(`${pathName}: front matter slug must live under /reference/device-support`);
    }
    if (!fm.rstsr_meta || typeof fm.rstsr_meta !== 'object') {
      issues.push(`${pathName}: missing rstsr_meta block`);
    } else {
      if (fm.rstsr_meta.date !== model.snap.date) issues.push(`${pathName}: rstsr_meta.date must be ${model.snap.date}`);
      if (fm.rstsr_meta.rstsr_version !== model.version) issues.push(`${pathName}: rstsr_meta.rstsr_version must be ${model.version}`);
      if (fm.rstsr_meta.reviewed !== 'partial') issues.push(`${pathName}: rstsr_meta.reviewed must be partial`);
      if (locale === 'en') {
        if (fm.rstsr_meta.ai_generated !== true) issues.push(`${pathName}: English page must declare ai_generated: true`);
      } else {
        if (fm.rstsr_meta.ai_generated !== 'translated') issues.push(`${pathName}: zh-hans page must declare ai_generated: translated`);
        if (fm.rstsr_meta.translated !== 'en') issues.push(`${pathName}: zh-hans page must declare translated: en`);
      }
    }
  }
  if (!/^:::warning\n[\s\S]*?\n:::$/m.test(text)) {
    issues.push(`${pathName}: generated pages must start with a Docusaurus warning admonition`);
  }
  if (!text.includes(t('sections.generated_warning'))) {
    issues.push(`${pathName}: missing localized generated-file warning`);
  }
  issues.push(...markdownHtmlIssues(pathName, text));
  issues.push(...exactDocsVersionIssues(pathName, text.replaceAll('../device-support', 'device-support'), model.version));
  issues.push(...scratchPathIssues(pathName, text.replaceAll('../device-support', 'device-support')));

  const headings = parseMarkdownHeadings(text);
  const h1 = headings.filter((h) => h.level === 1);
  if (h1.length !== 1) issues.push(`${pathName}: expected exactly one H1 heading, found ${h1.length}`);
  const structural = headings.filter((h) => h.level === 2 || h.level === 3);
  for (const heading of structural) {
    if (!heading.anchor) issues.push(`${pathName}: heading "${heading.title}" must carry an explicit {#anchor}`);
  }
  const anchors = headings.map((h) => h.anchor).filter(Boolean);
  const duplicates = anchors.filter((anchor, index) => anchors.indexOf(anchor) !== index);
  if (duplicates.length) issues.push(`${pathName}: duplicate heading anchors ${uniqueInOrder(duplicates).join(', ')}`);

  const tables = tablesWithCaptions(text);
  if (tables.length === 0) issues.push(`${pathName}: expected at least one Markdown table`);
  for (const table of tables) {
    if (!/^\*\*.+\*\*$/.test(table.caption)) {
      issues.push(`${pathName}: table at line ${table.line} must be preceded by a plain-text Markdown caption paragraph`);
    }
    table.rows.forEach((row, rowIndex) => {
      if (row.length !== table.headers.length) {
        issues.push(`${pathName}: table at line ${table.line} row ${rowIndex + 1} has ${row.length} cells, expected ${table.headers.length}`);
      }
      row.forEach((cell) => {
        if (!cell.trim()) issues.push(`${pathName}: table at line ${table.line} row ${rowIndex + 1} contains an empty cell`);
      });
    });
  }

  const links = markdownLinkTargets(text);
  for (const target of links) {
    if (target === 'pathname:///data/capabilities.json' || target.startsWith('#') || target.startsWith('./') || target.startsWith('../')) continue;
    if (target.startsWith('https://docs.rs/')) continue;
    issues.push(`${pathName}: unexpected link target ${target} (internal book links must be relative Markdown links)`);
  }
  if (!links.includes('pathname:///data/capabilities.json')) {
    issues.push(`${pathName}: missing pathname:///data/capabilities.json machine-JSON link`);
  }
  if (!text.includes('`reviewed: partial`')) issues.push(`${pathName}: missing reviewed: partial fact`);
  if (!text.includes(model.version)) issues.push(`${pathName}: missing version ${model.version}`);
  if (!text.includes(model.snap.date)) issues.push(`${pathName}: missing snapshot date ${model.snap.date}`);
  return issues;
}

function checkLegend(label, t, text, { statuses = [], routes = [], verifications = [] }) {
  const issues = [];
  for (const [group, tokens] of [['status', statuses], ['route', routes], ['verification', verifications]]) {
    if (!tokens.length) continue;
    if (!text.includes(`**${t(`legends.headings.${group}`)}**`)) issues.push(`${label}: missing ${group} legend heading`);
    for (const token of tokens) {
      const expected = `- ${token}: ${t(`legends.${group}.${token}`)}`;
      if (!text.includes(expected)) issues.push(`${label}: missing ${group} legend bullet ${expected}`);
    }
  }
  return issues;
}

function validateRegisterRows(label, model, table, devices, t, { includeClass, bookPrefix, indexPage }) {
  const issues = [];
  const expectedHeaders = [
    t('labels.concrete_device'),
    ...(includeClass ? [t('labels.device_class')] : []),
    t('labels.crate'),
    t('labels.features'),
    t('labels.runtime'),
    t('labels.docs'),
  ];
  if (JSON.stringify(table.headers) !== JSON.stringify(expectedHeaders)) {
    issues.push(`${label}: register header must be ${expectedHeaders.join(' | ')}`);
  }
  const rows = devices.map((device) => {
    const linkTarget =
      device.role === 'compute'
        ? `${bookPrefix}${device.page_slug}#${device.class === 'CPU BLAS' ? 'backend-register' : 'device-register'}`
        : '#transfer-endpoint';
    const cells = [];
    if (indexPage) {
      cells.push(`[${mdCodeToken(device.id)}](${linkTarget})`);
      cells.push(
        device.role === 'compute'
          ? `[${t(`classes.${device.class}.label`)}](${bookPrefix}${device.page_slug})`
          : `[${t('classes.transfer.label')}](#transfer-endpoint)`,
      );
    } else {
      cells.push(mdCodeToken(device.id));
    }
    cells.push(
      mdCodeToken(device.crate),
      expectedFeaturesCell(device, t),
      t(`runtimes.${device.runtime_key}`),
      `[docs.rs](${model.urls.deviceDocs(device)})`,
    );
    return cells;
  });
  compareRows(label, table.rows, rows, issues);
  return issues;
}

export function validateIndexPage(model, locale, pathName, text) {
  const issues = [...validateBookPageText(model, locale, pathName, text)];
  const t = model.t[locale];
  const vars = pageVars(model, t, 'index');
  const headings = parseMarkdownHeadings(text);
  const h2Anchors = headings.filter((h) => h.level === 2).map((h) => h.anchor);
  const expectedH2 = ['snapshot-and-scope', 'device-register', 'transfer-endpoint', 'function-device-index', 'known-gaps', 'completeness'];
  if (JSON.stringify(h2Anchors) !== JSON.stringify(expectedH2)) issues.push(`${pathName}: H2 anchors must be ${expectedH2.join(', ')}`);
  const allAnchors = nonNull(headings.map((h) => h.anchor));
  for (const anchor of ['register-notes', 'snapshot-and-scope', 'device-register', 'transfer-endpoint', 'function-device-index', 'known-gaps', 'completeness']) {
    if (!allAnchors.includes(anchor)) issues.push(`${pathName}: missing anchor #${anchor}`);
  }
  if (headings.filter((h) => h.level === 1)[0]?.title !== t('index.title')) issues.push(`${pathName}: H1 must be ${t('index.title')}`);
  if (!text.includes(t('index.snapshot_intro'))) issues.push(`${pathName}: missing snapshot scope note`);
  if (!text.includes(t('index.transfer_body'))) issues.push(`${pathName}: missing transfer endpoint explanation`);

  const tables = tablesWithCaptions(text);
  if (tables.length !== 2) issues.push(`${pathName}: expected 2 tables (register and function index), found ${tables.length}`);
  const expectedCaptions = [
    `**${t('index.register_caption', vars)}**`,
    `**${t('index.function_index_caption', vars)}**`,
  ];
  if (tables.length === 2 && JSON.stringify(tables.map((tb) => tb.caption)) !== JSON.stringify(expectedCaptions)) {
    issues.push(`${pathName}: table captions must match the localized register and function-index captions`);
  }

  const register = tableInSection(text, 'device-register');
  if (!register) issues.push(`${pathName}: missing device register table`);
  else {
    issues.push(...validateRegisterRows(`${pathName} (device register)`, model, register, model.devices, t, { includeClass: true, bookPrefix: './device-support/', indexPage: true }));
    if (register.rows.length !== 11) issues.push(`${pathName}: device register must have 11 rows`);
  }

  const fnTable = tableInSection(text, 'function-device-index');
  if (!fnTable) issues.push(`${pathName}: missing function/device index table`);
  else {
    const expectedHeaders = [t('labels.function'), ...model.classes.map((cls) => `[${t(`classes.${cls.label}.label`)}](./device-support/${cls.page_slug})`)];
    if (JSON.stringify(fnTable.headers) !== JSON.stringify(expectedHeaders)) issues.push(`${pathName}: function index header must link the five classes with relative links`);
    const expectedRows = ['eigh', 'eigvalsh'].map((api) => [
      `${mdCodeToken(api)} / ${mdCodeToken(`${api}_f`)}`,
      ...model.classes.map((cls) => functionDeviceStatuses(model, api, cls.label).join('; ')),
    ]);
    compareRows(`${pathName} (function index)`, fnTable.rows, expectedRows, issues);
  }
  const fnStatuses = uniqueInOrder(['eigh', 'eigvalsh'].flatMap((api) => model.classes.flatMap((cls) => functionDeviceStatuses(model, api, cls.label))));
  const sortedStatuses = STATUS_ORDER.filter((status) => fnStatuses.includes(status));
  issues.push(...checkLegend(`${pathName} (function index)`, t, text, { statuses: sortedStatuses }));

  const gaps = sectionSlice(text, 'known-gaps');
  if (!gaps) issues.push(`${pathName}: missing known gaps section`);
  else {
    const bullets = gaps.match(/^- /gm) ?? [];
    if (bullets.length < 8) issues.push(`${pathName}: known gaps section must list the known gaps`);
    for (const probe of ['DeviceCudaPinned', 'InvalidLayout', './device-support/cpu-blas', 'runtime-CI', 'compile-only', 'not verified']) {
      if (!gaps.includes(probe)) issues.push(`${pathName}: known gaps section missing ${probe}`);
    }
  }
  const completeness = sectionSlice(text, 'completeness');
  if (!completeness) issues.push(`${pathName}: missing completeness section`);
  else {
    if (!completeness.includes(String(model.records.length))) issues.push(`${pathName}: completeness section must state ${model.records.length} records`);
    if (!completeness.includes(String(model.forms.length)) || !completeness.includes(String(model.devices.length))) {
      issues.push(`${pathName}: completeness section must state forms × devices counts`);
    }
    if (!completeness.includes(t('index.completeness_intro'))) issues.push(`${pathName}: missing completeness scope paragraph`);
  }
  const footer = t('sections.footer_note', vars);
  if (!text.includes(footer)) issues.push(`${pathName}: missing generated footer note with machine JSON and book links`);
  if (text.includes('./index')) issues.push(`${pathName}: internal book links must resolve as directory-relative paths, not ./index`);
  return issues;
}

function nonNull(values) {
  return values.filter((v) => v !== null && v !== undefined);
}

function expectedEvidenceIds(model, records) {
  return evidenceIdsForRecords(model, records);
}

function validateEvidenceSection(label, model, t, text, expectedIds) {
  const issues = [];
  const evidenceSection = sectionSlice(text, 'evidence');
  if (!evidenceSection) {
    issues.push(`${label}: missing evidence section`);
    return issues;
  }
  const items = new Map();
  const lines = evidenceSection.split(/\r?\n/);
  let current = null;
  for (const line of lines) {
    const match = line.match(/^- `([^`]+)` — /);
    if (match) {
      current = match[1];
      items.set(current, [line]);
    } else if (current) {
      items.get(current).push(line);
    }
  }
  const expectedSet = new Set(expectedIds);
  const actualIds = [...items.keys()].filter((id) => model.evidenceMap.has(id));
  for (const id of expectedSet) {
    if (!items.has(id)) issues.push(`${label}: missing evidence entry ${id}`);
  }
  for (const id of actualIds) {
    if (!expectedSet.has(id)) issues.push(`${label}: unexpected evidence entry ${id}`);
  }
  const evidenceTypes = EVIDENCE_TYPE_ORDER.filter((type) => expectedIds.some((id) => model.evidenceMap.get(id)?.type === type));
  const h3 = parseMarkdownHeadings(text).filter((h) => h.level === 3).map((h) => h.anchor);
  for (const type of evidenceTypes) {
    if (!h3.includes(`evidence-${type}`)) issues.push(`${label}: missing evidence heading #evidence-${type}`);
  }
  for (const id of expectedIds) {
    const ev = model.evidenceMap.get(id);
    const itemText = (items.get(id) ?? []).join('\n');
    if (!itemText) continue;
    const title = t(`evidence.${id}.title`);
    const scope = t(`evidence.${id}.scope`);
    if (!itemText.includes(`**${title}**. ${scope}`)) issues.push(`${label}: evidence ${id} must carry its localized title and scope`);
    if (ev.paths?.length) {
      const key = ev.type === 'test' ? 'labels.test_paths' : 'labels.source_paths';
      const expectedPaths = ev.paths.map(mdCodeToken).join(t('labels.list_separator'));
      if (!itemText.includes(`  - ${t(key)}: ${expectedPaths}`)) issues.push(`${label}: evidence ${id} must list paths with its localized label`);
    }
    if (ev.workflow && !itemText.includes(`  - ${t('labels.workflow')}: ${mdCodeToken(ev.workflow)}`)) {
      issues.push(`${label}: evidence ${id} must list workflow ${ev.workflow}`);
    }
    if (ev.verification && !itemText.includes(`  - ${t('labels.evidence_level')}: ${ev.verification}`)) {
      issues.push(`${label}: evidence ${id} must list evidence level ${ev.verification}`);
    }
    if (ev.type === 'manual') {
      const expectedLines = [
        `  - ${t('labels.verification')}: runtime-manual`,
        `  - ${t('labels.host')}: ${ev.host}`,
        `  - ${t('labels.device')}: ${ev.device}`,
        `  - ${t('labels.driver')}: ${ev.driver}`,
        `  - ${t('labels.date')}: ${ev.date}`,
        `  - ${t('labels.commit')}: ${mdCodeToken(ev.commit)}`,
        `  - ${t('labels.libraries')}:`,
        ...Object.entries(ev.libraries).map(([key, value]) => `    - ${t(`manual.library_labels.${key}`)}: ${mdCodeToken(value)}`),
        `  - ${t('labels.commands')}:`,
        ...ev.commands.map((cmd) => `    - ${mdCodeToken(cmd)}`),
        `  - ${t('labels.outcome')}:`,
        ...manualOutcomeLines(model, t, id),
      ];
      for (const expected of expectedLines) {
        if (!itemText.includes(expected)) issues.push(`${label}: manual evidence ${id} missing ${JSON.stringify(expected)}`);
      }
    } else if (ev.commands?.length) {
      const expectedLines = [`  - ${t('labels.commands')}:`, ...ev.commands.map((cmd) => `    - ${mdCodeToken(cmd)}`)];
      for (const expected of expectedLines) {
        if (!itemText.includes(expected)) issues.push(`${label}: evidence ${id} missing ${JSON.stringify(expected)}`);
      }
    }
  }
  return issues;
}

function manualOutcomeLines(model, t, id) {
  const o = model.evidenceMap.get(id).outcome;
  const lines = [
    t('manual.outcome.entry_eigh', { passed: o.entry_eigh.passed }),
    t('manual.outcome.entry_eigvalsh', { passed: o.entry_eigvalsh.passed }),
    t('manual.outcome.linalg_entries', { passed: o.linalg_entries.passed, defined: o.linalg_entries.defined, gated_out: o.linalg_entries.gated_out }),
  ];
  if (o.eigh_manifest) lines.push(t('manual.outcome.eigh_manifest', { passed: o.eigh_manifest.passed }));
  return lines.map((line) => `    - ${line}`);
}

function validateConditionsSection(label, model, t, text, cls, devices, { checkKml = false } = {}) {
  const issues = [];
  const conditions = sectionSlice(text, 'conditions');
  if (!conditions) {
    issues.push(`${label}: missing conditions section`);
    return issues;
  }
  if (!conditions.includes(t('conditions.intro'))) issues.push(`${label}: missing conditions intro`);
  if (!conditions.includes(`**${t('conditions.device_conditions_heading')}**`)) issues.push(`${label}: missing device conditions heading`);
  if (!conditions.includes(`**${t('conditions.form_conditions_heading')}**`)) issues.push(`${label}: missing form conditions heading`);
  const blocks = new Map();
  let current = null;
  for (const line of conditions.split(/\r?\n/)) {
    const match = line.match(/^- `([^`]+)` — /);
    if (match) {
      current = match[1];
      blocks.set(current, []);
    } else if (current && /^  - /.test(line)) {
      blocks.get(current).push(line.slice(4));
    }
  }
  for (const formId of allFormIds(model)) {
    if (!blocks.has(formId)) issues.push(`${label}: conditions section missing form ${formId}`);
  }
  if (checkKml) {
    const kmlBehaviorKeys = ['kml_discard_eigenvectors', 'kml_builder_no_eigenvectors'];
    for (const formId of allFormIds(model)) {
      const block = (blocks.get(formId) ?? []).join('\n');
      const kmlRecords = recordsFor(model, { devices: devices.map((d) => d.id), form: formId, device: 'DeviceKML' });
      const expectedKeys = uniqueInOrder(kmlRecords.flatMap((r) => r.behavior ?? []));
      for (const key of kmlBehaviorKeys) {
        const present = block.includes(t(`behaviors.${key}`));
        if (expectedKeys.includes(key) && !present) issues.push(`${label}: ${formId} must carry behavior ${key}`);
        if (!expectedKeys.includes(key) && present) issues.push(`${label}: ${formId} must not carry behavior ${key}`);
      }
      const stackedExpected = kmlRecords.some((r) => r.reason === 'kml_stacked_refused');
      const stackedPresent = block.includes(t('reasons.kml_stacked_refused'));
      if (stackedExpected && !stackedPresent) issues.push(`${label}: ${formId} must carry the KML stacked InvalidLayout reason`);
      if (!stackedExpected && stackedPresent) issues.push(`${label}: ${formId} must not carry the KML stacked InvalidLayout reason`);
    }
  }
  return issues;
}

function validateEvidenceCoverage(label, model, t, text, formIds, deviceIds) {
  const issues = [];
  const section = sectionSlice(text, 'evidence-coverage');
  if (!section) return [`${label}: missing evidence coverage section`];
  if (!section.includes(t('sections.evidence_coverage_intro'))) issues.push(`${label}: missing evidence coverage intro`);
  for (const formId of formIds) {
    const records = recordsFor(model, { devices: deviceIds, form: formId });
    const ids = evidenceIdsForRecords(model, records);
    const line = `- ${mdCodeToken(formId)} — ${ids.map(mdCodeToken).join(t('labels.list_separator'))}`;
    if (!section.includes(line)) issues.push(`${label}: evidence coverage line for ${formId} must list ${ids.join(', ')}`);
  }
  return issues;
}

export function validateSinglePage(model, locale, cls, pathName, text) {
  const issues = [...validateBookPageText(model, locale, pathName, text)];
  const t = model.t[locale];
  const vars = pageVars(model, t, 'class');
  const devices = model.classes.find((c) => c.label === cls.label).device_ids.map((id) => model.deviceMap.get(id));
  const device = devices[0];
  const records = recordsFor(model, { devices: [device.id] });
  const headings = parseMarkdownHeadings(text);
  const h2Anchors = headings.filter((h) => h.level === 2).map((h) => h.anchor);
  const expectedH2 = ['device-register', 'form-coverage', 'conditions', 'evidence-coverage', 'evidence'];
  if (JSON.stringify(h2Anchors) !== JSON.stringify(expectedH2)) issues.push(`${pathName}: H2 anchors must be ${expectedH2.join(', ')}`);
  if (headings.filter((h) => h.level === 1)[0]?.title !== t(`classes.${cls.label}.label`)) {
    issues.push(`${pathName}: H1 must be ${t(`classes.${cls.label}.label`)}`);
  }
  if (!text.includes(t(`classes.${cls.label}.intro`))) issues.push(`${pathName}: missing class intro`);

  const tables = tablesWithCaptions(text);
  if (tables.length !== 2) issues.push(`${pathName}: expected 2 tables (register and form coverage), found ${tables.length}`);
  const expectedCaptions = [
    `**${t('sections.register_caption', { version: vars.version, date: vars.date, class: t(`classes.${cls.label}.label`), device: device.id })}**`,
    `**${t('sections.forms_caption', { version: vars.version, date: vars.date, class: t(`classes.${cls.label}.label`), device: device.id })}**`,
  ];
  if (tables.length === 2 && JSON.stringify(tables.map((tb) => tb.caption)) !== JSON.stringify(expectedCaptions)) {
    issues.push(`${pathName}: table captions must match the localized register and form coverage captions`);
  }

  const register = tableInSection(text, 'device-register');
  if (!register) issues.push(`${pathName}: missing device register table`);
  else issues.push(...validateRegisterRows(`${pathName} (device register)`, model, register, devices, t, { includeClass: false, bookPrefix: './', indexPage: false }));

  const formTable = tableInSection(text, 'form-coverage');
  if (!formTable) issues.push(`${pathName}: missing form coverage table`);
  else {
    const expectedHeaders = [t('labels.form_key'), t('labels.call_forms'), t('labels.status'), t('labels.route'), t('labels.verification')];
    if (JSON.stringify(formTable.headers) !== JSON.stringify(expectedHeaders)) issues.push(`${pathName}: form coverage header mismatch`);
    const expectedRows = allFormIds(model).map((formId) => {
      const record = oneRecord(model, formId, device.id);
      return [mdCodeToken(formId), callFormsForDevice(model, formId, device.id).join('; '), record.status, record.route, record.verification];
    });
    compareRows(`${pathName} (form coverage)`, formTable.rows, expectedRows, issues);
  }
  const used = {
    statuses: STATUS_ORDER.filter((s) => records.some((r) => r.status === s)),
    routes: ROUTE_ORDER.filter((r) => records.some((x) => x.route === r)),
    verifications: VERIFICATION_ORDER.filter((v) => records.some((r) => r.verification === v)),
  };
  issues.push(...checkLegend(`${pathName} (form coverage)`, t, text, used));
  issues.push(...validateConditionsSection(pathName, model, t, text, cls, devices));
  const expectedIds = expectedEvidenceIds(model, records);
  issues.push(...validateEvidenceCoverage(pathName, model, t, text, allFormIds(model), [device.id]));
  issues.push(...validateEvidenceSection(pathName, model, t, text, expectedIds));
  if (!text.includes(t('sections.footer_note', vars))) issues.push(`${pathName}: missing generated footer note`);
  if (records.some((r) => r.verification === 'runtime-manual')) {
    const manualRefs = model.evidence.filter((entry) => entry.type === 'manual' && records.some((r) => r.evidence.includes(entry.id)));
    if (manualRefs.length === 0) issues.push(`${pathName}: runtime-manual page must reference a manual evidence entry`);
    for (const ev of manualRefs) {
      if (!text.includes(ev.commit)) issues.push(`${pathName}: manual-evidence page must carry the manual run commit ${ev.commit}`);
    }
  }
  if (cls.label === 'Serial') {
    for (const trait of ['EighAPI', 'EigvalshAPI']) {
      if (!text.includes(trait)) issues.push(`${pathName}: Serial page must mention ${trait}`);
    }
  }
  if (cls.label === 'Faer') {
    if (!text.includes('DeviceCpu')) issues.push(`${pathName}: Faer page must document the DeviceCpu alias`);
  }
  return issues;
}

export function validateCpuPage(model, locale, pathName, text) {
  const issues = [...validateBookPageText(model, locale, pathName, text)];
  const t = model.t[locale];
  const vars = pageVars(model, t, 'class');
  const cls = model.classes.find((c) => c.label === 'CPU BLAS');
  const devices = cls.device_ids.map((id) => model.deviceMap.get(id));
  const deviceIds = cls.device_ids;
  const records = recordsFor(model, { devices: deviceIds });
  const backends = cpuDeviceIds(model);
  const shortHeaders = backends.map((id) => BACKEND_SHORT[id]);
  const headings = parseMarkdownHeadings(text);
  const h2Anchors = headings.filter((h) => h.level === 2).map((h) => h.anchor);
  const expectedH2 = ['backend-register', 'form-coverage', 'backend-status', 'backend-verification', 'backend-evidence', 'kml-exception', 'conditions', 'evidence-coverage', 'evidence'];
  if (JSON.stringify(h2Anchors) !== JSON.stringify(expectedH2)) issues.push(`${pathName}: H2 anchors must be ${expectedH2.join(', ')}`);
  if (headings.filter((h) => h.level === 1)[0]?.title !== t('classes.CPU BLAS.label')) issues.push(`${pathName}: H1 must be ${t('classes.CPU BLAS.label')}`);
  if (!text.includes(t('classes.CPU BLAS.intro'))) issues.push(`${pathName}: missing CPU BLAS class intro`);

  const tables = tablesWithCaptions(text);
  if (tables.length !== 4) issues.push(`${pathName}: expected 4 tables (register, forms, status, verification), found ${tables.length}`);
  const captionVars = { version: vars.version, date: vars.date, class: t('classes.CPU BLAS.label'), device: devices[0].id };
  const expectedCaptions = [
    `**${t('sections.backend_register_caption', captionVars)}**`,
    `**${t('sections.cpu_forms_caption', captionVars)}**`,
    `**${t('sections.backend_status_caption', captionVars)}**`,
    `**${t('sections.backend_verification_caption', captionVars)}**`,
  ];
  if (tables.length === 4 && JSON.stringify(tables.map((tb) => tb.caption)) !== JSON.stringify(expectedCaptions)) {
    issues.push(`${pathName}: CPU table captions must match the localized captions`);
  }

  const register = tableInSection(text, 'backend-register');
  if (!register) issues.push(`${pathName}: missing backend register table`);
  else issues.push(...validateRegisterRows(`${pathName} (backend register)`, model, register, devices, t, { includeClass: false, bookPrefix: './', indexPage: false }));

  const formTable = tableInSection(text, 'form-coverage');
  if (!formTable) issues.push(`${pathName}: missing CPU form coverage table`);
  else {
    const expectedHeaders = [t('labels.form_key'), t('labels.call_forms'), t('labels.route')];
    if (JSON.stringify(formTable.headers) !== JSON.stringify(expectedHeaders)) issues.push(`${pathName}: CPU form coverage header mismatch`);
    const expectedRows = allFormIds(model).map((formId) => {
      const form = model.formMap.get(formId);
      return [mdCodeToken(formId), form.call_forms.join('; '), classFormSummary(model, form.api, formId, 'CPU BLAS').route];
    });
    compareRows(`${pathName} (form coverage)`, formTable.rows, expectedRows, issues);
  }
  const routeTokens = ROUTE_ORDER.filter((route) => allFormIds(model).some((formId) => {
    const form = model.formMap.get(formId);
    return classFormSummary(model, form.api, formId, 'CPU BLAS').route.split('; ').includes(route);
  }));
  issues.push(...checkLegend(`${pathName} (form coverage)`, t, text, { routes: routeTokens }));

  const statusTable = tableInSection(text, 'backend-status');
  if (!statusTable) issues.push(`${pathName}: missing backend status matrix`);
  else {
    const expectedHeaders = [t('labels.form_key'), ...shortHeaders];
    if (JSON.stringify(statusTable.headers) !== JSON.stringify(expectedHeaders)) {
      issues.push(`${pathName}: backend status matrix header must be ${expectedHeaders.join(' | ')}`);
    }
    const expectedRows = allFormIds(model).map((formId) => [
      mdCodeToken(formId),
      ...backends.map((deviceId) => oneRecord(model, formId, deviceId).status),
    ]);
    compareRows(`${pathName} (backend status)`, statusTable.rows, expectedRows, issues);
  }
  const statuses = STATUS_ORDER.filter((s) => records.some((r) => r.status === s));
  issues.push(...checkLegend(`${pathName} (status)`, t, text, { statuses }));

  const verificationTable = tableInSection(text, 'backend-verification');
  if (!verificationTable) issues.push(`${pathName}: missing backend verification matrix`);
  else {
    const expectedHeaders = [t('labels.form_key'), ...shortHeaders];
    if (JSON.stringify(verificationTable.headers) !== JSON.stringify(expectedHeaders)) {
      issues.push(`${pathName}: backend verification matrix header must be ${expectedHeaders.join(' | ')}`);
    }
    const expectedRows = allFormIds(model).map((formId) => [
      mdCodeToken(formId),
      ...backends.map((deviceId) => oneRecord(model, formId, deviceId).verification),
    ]);
    compareRows(`${pathName} (backend verification)`, verificationTable.rows, expectedRows, issues);
  }
  const verifications = VERIFICATION_ORDER.filter((v) => records.some((r) => r.verification === v));
  issues.push(...checkLegend(`${pathName} (verification)`, t, text, { verifications }));

  const backendColumns = t('sections.backend_columns', { columns: backends.map(mdCodeToken).join(t('labels.list_separator')) });
  const columnCount = text.split(backendColumns).length - 1;
  if (columnCount !== 2) issues.push(`${pathName}: backend column mapping paragraph must appear before both matrices`);

  const evidenceNotes = sectionSlice(text, 'backend-evidence');
  if (!evidenceNotes) issues.push(`${pathName}: missing backend evidence section`);
  else {
    if (!evidenceNotes.includes(t('sections.backend_evidence_notes_intro'))) issues.push(`${pathName}: missing backend evidence intro`);
    if (!evidenceNotes.includes(t('sections.backend_evidence_note'))) issues.push(`${pathName}: missing backend evidence note`);
    for (const deviceId of backends) {
      if (!evidenceNotes.includes(`- ${mdCodeToken(deviceId)} — `)) issues.push(`${pathName}: missing backend evidence bullet for ${deviceId}`);
    }
  }

  const kml = sectionSlice(text, 'kml-exception');
  if (!kml) issues.push(`${pathName}: missing KML exception section`);
  else {
    for (const probe of ['InvalidLayout', 'eigvals_only = true']) {
      if (!kml.includes(probe)) issues.push(`${pathName}: KML exception section missing ${probe}`);
    }
    for (const formId of kmlGapForms(model)) {
      if (!kml.includes(mdCodeToken(formId))) issues.push(`${pathName}: KML exception must name stacked form ${formId}`);
    }
    for (const formId of kml2dForms(model)) {
      if (!kml.includes(mdCodeToken(formId))) issues.push(`${pathName}: KML exception must name 2-D tuple form ${formId}`);
    }
    if (!kml.includes(t('behaviors.kml_discard_eigenvectors'))) issues.push(`${pathName}: KML exception must state the 2-D tuple compute/discard behavior`);
    if (!kml.includes(t('behaviors.kml_builder_no_eigenvectors'))) issues.push(`${pathName}: KML exception must state builder eigenvalues-only behavior`);
    if (!kml.includes(t('reasons.kml_stacked_refused'))) issues.push(`${pathName}: KML exception must state the stacked InvalidLayout refusal`);
    if (!kml.includes(t('sections.kml_exception_verification'))) issues.push(`${pathName}: KML exception must state KML verification limits`);
  }

  issues.push(...validateConditionsSection(pathName, model, t, text, cls, devices, { checkKml: true }));
  issues.push(...validateEvidenceCoverage(pathName, model, t, text, allFormIds(model), deviceIds));
  const expectedIds = expectedEvidenceIds(model, records);
  issues.push(...validateEvidenceSection(pathName, model, t, text, expectedIds));
  if (!text.includes(t('sections.footer_note', vars))) issues.push(`${pathName}: missing generated footer note`);
  return issues;
}

export function validateBilingualPages(model, files) {
  const issues = [];
  const pairs = [['en', 'zh-hans', 'book/docs/reference/device-support/index.mdx', 'book/i18n/zh-hans/docusaurus-plugin-content-docs/current/reference/device-support/index.mdx']];
  for (const cls of model.classes) {
    pairs.push([
      'en',
      'zh-hans',
      `book/docs/reference/device-support/${cls.page_slug}.mdx`,
      `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/reference/device-support/${cls.page_slug}.mdx`,
    ]);
  }
  for (const [enLocale, zhLocale, enPath, zhPath] of pairs) {
    const en = files.get(enPath)?.content;
    const zh = files.get(zhPath)?.content;
    if (typeof en !== 'string' || typeof zh !== 'string') continue;
    const label = `bilingual ${enPath}`;
    const enHeadings = parseMarkdownHeadings(en);
    const zhHeadings = parseMarkdownHeadings(zh);
    const enAnchors = enHeadings.map((h) => h.anchor);
    const zhAnchors = zhHeadings.map((h) => h.anchor);
    if (JSON.stringify(enAnchors) !== JSON.stringify(zhAnchors)) {
      issues.push(`${label}: heading anchors must match between locales (${enAnchors.join(', ')} vs ${zhAnchors.join(', ')})`);
    }
    const enLevels = enHeadings.map((h) => `${h.level}:${h.anchor ?? ''}`);
    const zhLevels = zhHeadings.map((h) => `${h.level}:${h.anchor ?? ''}`);
    if (JSON.stringify(enLevels) !== JSON.stringify(zhLevels)) {
      issues.push(`${label}: heading levels/anchors must match between locales`);
    }
    const enTables = parseMarkdownTables(en);
    const zhTables = parseMarkdownTables(zh);
    if (enTables.length !== zhTables.length) {
      issues.push(`${label}: table count differs between locales (${enTables.length} vs ${zhTables.length})`);
    } else {
      for (let index = 0; index < enTables.length; index += 1) {
        const et = enTables[index];
        const zt = zhTables[index];
        const tlabel = `${label} table ${index + 1}`;
        if (et.headers.length !== zt.headers.length) issues.push(`${tlabel}: header column count differs`);
        if (et.rows.length !== zt.rows.length) {
          issues.push(`${tlabel}: row count differs (${et.rows.length} vs ${zt.rows.length})`);
          continue;
        }
        const enKeys = tableKeys(et);
        const zhKeys = tableKeys(zt);
        if (JSON.stringify(enKeys) !== JSON.stringify(zhKeys)) issues.push(`${tlabel}: row keys differ between locales`);
        const isRegister = enKeys.length > 0 && enKeys.every((key) => key.startsWith('Device'));
        if (isRegister) {
          for (let r = 0; r < et.rows.length; r += 1) {
            if (et.rows[r].length !== zt.rows[r].length) {
              issues.push(`${tlabel}: row ${r + 1} cell count differs`);
              continue;
            }
            for (let c = 0; c < et.rows[r].length; c += 1) {
              const enCell = et.rows[r][c];
              const zhCell = zt.rows[r][c];
              const enCodes = markdownCodeTokens(enCell).sort();
              const zhCodes = markdownCodeTokens(zhCell).sort();
              if (JSON.stringify(enCodes) !== JSON.stringify(zhCodes)) {
                issues.push(`${tlabel}: row ${r + 1} cell ${c + 1} code tokens differ between locales`);
              }
              const enLinks = markdownLinkTargets(enCell).sort();
              const zhLinks = markdownLinkTargets(zhCell).sort();
              if (JSON.stringify(enLinks) !== JSON.stringify(zhLinks)) {
                issues.push(`${tlabel}: row ${r + 1} cell ${c + 1} link targets differ between locales`);
              }
            }
          }
        } else if (JSON.stringify(et.rows) !== JSON.stringify(zt.rows)) {
          issues.push(`${tlabel}: plain token rows must be identical between locales`);
        }
        const enHeadersCodes = et.headers.flatMap((cell) => markdownCodeTokens(cell)).sort();
        const zhHeadersCodes = zt.headers.flatMap((cell) => markdownCodeTokens(cell)).sort();
        if (JSON.stringify(enHeadersCodes) !== JSON.stringify(zhHeadersCodes)) {
          issues.push(`${tlabel}: header code tokens differ between locales`);
        }
        const enHeadersLinks = et.headers.flatMap((cell) => markdownLinkTargets(cell)).sort();
        const zhHeadersLinks = zt.headers.flatMap((cell) => markdownLinkTargets(cell)).sort();
        if (JSON.stringify(enHeadersLinks) !== JSON.stringify(zhHeadersLinks)) {
          issues.push(`${tlabel}: header link targets differ between locales`);
        }
      }
    }
    const enCodes = markdownCodeTokens(en).sort();
    const zhCodes = markdownCodeTokens(zh).sort();
    if (JSON.stringify(enCodes) !== JSON.stringify(zhCodes)) {
      const onlyEn = enCodes.filter((token) => !zhCodes.includes(token));
      const onlyZh = zhCodes.filter((token) => !enCodes.includes(token));
      issues.push(`${label}: code tokens differ between locales (only-en: ${uniqueInOrder(onlyEn).slice(0, 8).join(', ')}; only-zh: ${uniqueInOrder(onlyZh).slice(0, 8).join(', ')})`);
    }
    const enLinks = markdownLinkTargets(en).sort();
    const zhLinks = markdownLinkTargets(zh).sort();
    if (JSON.stringify(enLinks) !== JSON.stringify(zhLinks)) {
      issues.push(`${label}: link targets differ between locales`);
    }
    for (const probe of [model.version, model.snap.date, model.snap.source_commit.slice(0, 8), 'reviewed: partial']) {
      if (!en.includes(probe) || !zh.includes(probe)) issues.push(`${label}: snapshot fact ${probe} must appear in both locales`);
    }
    if (!en.includes('pathname:///data/capabilities.json') || !zh.includes('pathname:///data/capabilities.json')) {
      issues.push(`${label}: requires the pathname:///data/capabilities.json link in both locales`);
    }
    issues.push(...markdownHtmlIssues(`${label} (en)`, en));
    issues.push(...markdownHtmlIssues(`${label} (zh)`, zh));
  }
  return issues;
}

export function validateGeneratedOutputs(model, files) {
  const issues = [];
  for (const api of ['eigh', 'eigvalsh']) {
    const text = files.get(API_DOC_PATHS[api])?.content;
    if (typeof text !== 'string') {
      issues.push(`missing generated API projection ${API_DOC_PATHS[api]}`);
      continue;
    }
    issues.push(...validateApiBlockText(model, api, text));
    issues.push(...authoredDriverScopeIssues(API_DOC_PATHS[api], text));
  }

  const facade = files.get(FACADE_DOC_PATH)?.content;
  if (typeof facade !== 'string') issues.push(`missing generated facade page ${FACADE_DOC_PATH}`);
  else {
    const expected = renderFacadePage(model);
    if (facade !== expected) issues.push(`${FACADE_DOC_PATH}: generated facade page is stale or was hand-edited`);
    issues.push(...validateFacadePageText(model, facade));
  }

  const enIndex = 'book/docs/reference/device-support/index.mdx';
  const zhIndex = 'book/i18n/zh-hans/docusaurus-plugin-content-docs/current/reference/device-support/index.mdx';
  for (const [locale, file] of [['en', enIndex], ['zh-hans', zhIndex]]) {
    const text = files.get(file)?.content;
    if (typeof text !== 'string') issues.push(`missing generated page ${file}`);
    else issues.push(...validateIndexPage(model, locale, file, text));
  }
  for (const cls of model.classes) {
    const enPath = `book/docs/reference/device-support/${cls.page_slug}.mdx`;
    const zhPath = `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/reference/device-support/${cls.page_slug}.mdx`;
    const en = files.get(enPath)?.content;
    const zh = files.get(zhPath)?.content;
    if (typeof en !== 'string') issues.push(`missing generated page ${enPath}`);
    if (typeof zh !== 'string') issues.push(`missing generated page ${zhPath}`);
    if (typeof en === 'string') {
      if (cls.label === 'CPU BLAS') issues.push(...validateCpuPage(model, 'en', enPath, en));
      else issues.push(...validateSinglePage(model, 'en', cls, enPath, en));
    }
    if (typeof zh === 'string') {
      if (cls.label === 'CPU BLAS') issues.push(...validateCpuPage(model, 'zh-hans', zhPath, zh));
      else issues.push(...validateSinglePage(model, 'zh-hans', cls, zhPath, zh));
    }
  }
  issues.push(...validateBilingualPages(model, files));

  const capsText = files.get(CAPABILITIES_PATH)?.content;
  if (typeof capsText !== 'string') issues.push(`missing generated ${CAPABILITIES_PATH}`);
  else {
    const verified = verifyCapabilitiesText(capsText);
    issues.push(...verified.issues);
    if (verified.parsed) {
      const caps = verified.parsed;
      if (caps.checksum?.target !== CHECKSUM_TARGET) issues.push('capabilities.json: checksum target description mismatch');
      if (caps.version !== model.version) issues.push('capabilities.json: version mismatch');
      if (caps.snapshot?.date !== model.snap.date || caps.snapshot?.source_commit !== model.snap.source_commit) {
        issues.push('capabilities.json: snapshot mismatch');
      }
      if (caps.urls?.book !== model.urls.book(indexPath())) issues.push(`capabilities.json: urls.book must be ${model.urls.book(indexPath())}`);
      if (caps.urls?.machine_json !== model.urls.json) issues.push(`capabilities.json: urls.machine_json must be ${model.urls.json}`);
      if (caps.urls?.cpu_blas_detail !== model.urls.book(`${indexPath()}/cpu-blas`)) {
        issues.push('capabilities.json: urls.cpu_blas_detail must point at the CPU BLAS detail page under /docs');
      }
      if (caps.records?.length !== 99) issues.push(`capabilities.json: expected 99 records, found ${caps.records?.length}`);
      if (caps.devices?.length !== 11) issues.push(`capabilities.json: expected 11 devices, found ${caps.devices?.length}`);
      if (caps.public_classes?.length !== 5) issues.push(`capabilities.json: expected 5 public classes, found ${caps.public_classes?.length}`);
      if (caps.evidence?.length !== model.evidence.length) issues.push('capabilities.json: evidence count mismatch');
      if (caps.forms?.length !== 9) issues.push('capabilities.json: expected 9 forms');
      const capsFormMap = new Map((caps.forms ?? []).map((f) => [f.id, f]));
      for (const f of model.forms) {
        const cf = capsFormMap.get(f.id);
        if (!cf) {
          issues.push(`capabilities.json: missing form ${f.id}`);
          continue;
        }
        if (JSON.stringify(cf.call_forms) !== JSON.stringify(f.call_forms)) {
          issues.push(`capabilities.json: ${f.id} call_forms do not match the ledger`);
        }
        if (JSON.stringify(cf.device_call_forms ?? null) !== JSON.stringify(f.device_call_forms ?? null)) {
          issues.push(`capabilities.json: ${f.id} device_call_forms do not match the ledger`);
        }
      }
      if (caps.counts?.records !== 99 || caps.counts?.forms !== 9) issues.push('capabilities.json: counts mismatch');
      if (caps.counts?.by_api?.eigh !== 44 || caps.counts?.by_api?.eigvalsh !== 55) issues.push('capabilities.json: by_api counts must be 44/55');
      if (caps.counts?.by_status?.['not applicable'] !== 9) issues.push('capabilities.json: expected 9 transfer endpoint not-applicable records');
      if ('null' in (caps.counts?.by_class ?? {})) issues.push('capabilities.json: by_class must exclude transfer endpoints (no "null" key)');
      if (caps.counts?.by_class?.['CPU BLAS'] !== 54 || caps.counts?.by_class?.CUDA !== 9 || caps.counts?.by_class?.Faer !== 9 || caps.counts?.by_class?.HIP !== 9 || caps.counts?.by_class?.Serial !== 9) {
        issues.push('capabilities.json: by_class counts must cover the five public compute classes only');
      }
      if (caps.counts?.by_role?.compute !== 90 || caps.counts?.by_role?.transfer !== 9 || caps.counts?.transfer_endpoint_records !== 9) {
        issues.push('capabilities.json: by_role/transfer_endpoint_records counts must be 90/9');
      }
      for (const device of model.devices) {
        if (caps.counts?.by_device?.[device.id] !== 9) issues.push(`capabilities.json: by_device.${device.id} must be 9`);
      }
      for (const device of caps.devices ?? []) {
        if (device.role === 'compute') {
          if (!device.book_url?.startsWith(`${model.urls.bookBase}/`)) issues.push(`capabilities.json: device ${device.id} book_url must be under ${model.urls.bookBase}`);
        } else if (device.book_url !== model.urls.book(`${indexPath()}#transfer-endpoint`)) {
          issues.push('capabilities.json: transfer device book_url must target #transfer-endpoint');
        }
        if (!device.docs_url?.startsWith('https://docs.rs/') || !device.docs_url.includes(`/${model.version}/`)) {
          issues.push(`capabilities.json: device ${device.id} docs_url must use exact version ${model.version}`);
        }
      }
      const transfer = caps.records?.filter((r) => r.device === 'DeviceCudaPinned') ?? [];
      if (transfer.length !== 9 || transfer.some((r) => r.status !== 'not applicable' || r.device_class !== null)) {
        issues.push('capabilities.json: transfer endpoint records must be 9 not-applicable records with null class');
      }
      const kmlBuilder = caps.records?.find((r) => r.id === 'eigvalsh.builder@DeviceKML');
      if (!kmlBuilder) issues.push('capabilities.json: KML eigvalsh.builder record missing');
      else if (kmlBuilder.behavior.includes('kml_discard_eigenvectors')) issues.push('capabilities.json: KML builder must not claim compute/discard eigenvectors');
      for (const r of caps.records ?? []) {
        if (r.device === 'DeviceKML' && r.form === 'eigvalsh.builder' && r.behavior.includes('kml_discard_eigenvectors')) {
          issues.push('capabilities.json: KML builder discard behavior leaked');
        }
        if (r.device === 'DeviceKML' && r.form.endsWith('.builder') && r.behavior.includes('kml_discard_eigenvectors')) {
          issues.push('capabilities.json: KML builder discard behavior leaked');
        }
      }
      issues.push(...exactDocsVersionIssues(CAPABILITIES_PATH, capsText, model.version));
      issues.push(...scratchPathIssues(CAPABILITIES_PATH, capsText));
    }
  }

  for (const [filePath, { content, kind }] of files) {
    if (kind === 'book-page' && filePath.endsWith('.json')) {
      issues.push(...scratchPathIssues(filePath, content));
    }
  }
  return issues;
}

export function validateAllOffline({ model, files, includeFreshness = false, repoRoot = model.rootDir }) {
  const issues = [];
  issues.push(...validateLedger(model));
  issues.push(...scanImplementors(model).issues);
  issues.push(...validateBookMetadata({ rootDir: repoRoot, version: model.version }).issues);
  issues.push(...validateWiring({ rootDir: repoRoot, version: model.version }));
  if (files) {
    issues.push(...validateGeneratedOutputs(model, files));
    if (includeFreshness) {
      for (const [rel, { content }] of files) {
        const abs = path.join(repoRoot, rel);
        if (!fs.existsSync(abs)) issues.push(`generated output missing: ${rel}`);
        else {
          const current = fs.readFileSync(abs, 'utf8');
          if (current !== content) issues.push(`generated output is stale: ${rel}`);
        }
      }
    }
  }
  return issues;
}
