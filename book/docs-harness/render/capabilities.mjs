// Builds the machine-readable capability record. Snapshot facts are curated
// inputs; output is deterministic (no wall-clock time, no ambient HEAD).

import {
  sha256Hex,
  mdCode,
} from './common.mjs';
import {
  EVIDENCE_LEVELS,
  EVIDENCE_TYPE_ORDER,
  ROUTE_ORDER,
  STATUS_ORDER,
  VERIFICATION_ORDER,
  allFormIds,
  indexPath,
  cpuFacts,
  manualSummary,
} from './ledger.mjs';
import { evidenceCounts } from './views.mjs';

export const CHECKSUM_TARGET =
  'SHA-256 over the UTF-8 JSON text of this document with the top-level "checksum" field omitted, serialized with two-space indentation and a trailing newline.';

function orderedEvidence(model, ev) {
  const t = model.t.en;
  const out = {
    id: ev.id,
    type: ev.type,
  };
  if (ev.kind) out.kind = ev.kind;
  out.title = t(`evidence.${ev.id}.title`);
  out.scope = t(`evidence.${ev.id}.scope`);
  if (ev.paths) out.paths = [...ev.paths];
  if (ev.commands) out.commands = [...ev.commands];
  if (ev.workflow) out.workflow = ev.workflow;
  if (ev.verification) out.verification = ev.verification;
  if (ev.host) out.host = ev.host;
  if (ev.device) out.device = ev.device;
  if (ev.driver) out.driver = ev.driver;
  if (ev.libraries) out.libraries = { ...ev.libraries };
  if (ev.date) out.date = ev.date;
  if (ev.commit) out.commit = ev.commit;
  if (ev.outcome) out.outcome = JSON.parse(JSON.stringify(ev.outcome));
  return out;
}

function countsBy(records, key) {
  const counts = {};
  for (const r of records) counts[r[key]] = (counts[r[key]] ?? 0) + 1;
  return Object.fromEntries(Object.entries(counts).sort(([a], [b]) => a.localeCompare(b)));
}

export function buildCapabilities(model) {
  const t = model.t.en;
  const base = model.urls.bookBase;
  const records = model.records.map((r) => {
    const out = {
      id: r.id,
      form: r.form,
      api: r.api,
      device: r.device,
      device_class: r.device_class,
      status: r.status,
      route: r.route,
      route_detail: r.route_detail,
      verification: r.verification,
      lifecycle: r.lifecycle,
      gap_kind: r.gap_kind,
      reason: r.reason,
      reason_text: r.reason ? t(`reasons.${r.reason}`, { api: mdCode(r.api) }) : null,
      behavior: [...r.behavior],
      conditions: r.conditions.map((c) => ({ ...c, values: c.values ? [...c.values] : undefined })),
      call_forms: r.call_forms ? [...r.call_forms] : null,
      evidence: [...r.evidence],
    };
    return out;
  });
  const computeRecords = records.filter((r) => r.device_class !== null);
  const transferRecords = records.filter((r) => r.device_class === null);
  const byDevice = Object.fromEntries(model.devices.map((d) => [d.id, records.filter((r) => r.device === d.id).length]));

  const devices = model.devices.map((d) => {
    const bookRoute =
      d.role === 'compute'
        ? `${base}${indexPath()}/${d.page_slug}`
        : `${base}${indexPath()}#transfer-endpoint`;
    return {
      id: d.id,
      class: d.class,
      role: d.role,
      page_slug: d.page_slug,
      crate: d.crate,
      rust_path: d.rust_path,
      features: d.features.map((f) => ({ crate: f.crate, features: [...f.features] })),
      feature_note: d.feature_note_key ? t(d.feature_note_key) : null,
      runtime_key: d.runtime_key,
      runtime: t(`runtimes.${d.runtime_key}`),
      platform_key: d.platform_key,
      docs_rs_path: d.docs_rs_path,
      docs_url: model.urls.deviceDocs(d),
      book_url: bookRoute,
      source_refs: [...d.source_refs],
      aliases: [...d.aliases],
      note: d.note_key ? t(d.note_key) : null,
    };
  });

  const publicClasses = model.classes.map((cls) => ({
    id: cls.id,
    label: cls.label,
    position: cls.position,
    page_slug: cls.page_slug,
    device_ids: [...cls.device_ids],
    book_url: `${base}${indexPath()}/${cls.page_slug}`,
    summary: t(`classes.${cls.label}.summary`),
  }));

  const forms = model.forms.map((f) => ({
    id: f.id,
    api: f.api,
    label: t(`forms.${f.id}.label`),
    call_forms: [...f.call_forms],
    ...(f.device_call_forms
      ? {
          device_call_forms: Object.fromEntries(
            Object.entries(f.device_call_forms).map(([deviceId, calls]) => [deviceId, [...calls]]),
          ),
        }
      : {}),
  }));

  const evidence = model.evidence.map((ev) => orderedEvidence(model, ev));
  const evCounts = evidenceCounts(model);
  const facts = cpuFacts(model, t);

  const counts = {
    records: model.records.length,
    concrete_devices: model.devices.length,
    public_classes: model.classes.length,
    forms: model.forms.length,
    by_api: {
      eigh: records.filter((r) => r.api === 'eigh').length,
      eigvalsh: records.filter((r) => r.api === 'eigvalsh').length,
    },
    by_class: countsBy(computeRecords, 'device_class'),
    by_role: {
      compute: computeRecords.length,
      transfer: transferRecords.length,
    },
    transfer_endpoint_records: transferRecords.length,
    by_device: byDevice,
    by_status: countsBy(records, 'status'),
    by_verification: countsBy(records, 'verification'),
    by_route: countsBy(records, 'route'),
    by_form: Object.fromEntries(allFormIds(model).map((form) => [form, records.filter((r) => r.form === form).length])),
    evidence: {
      total: evCounts.total,
      source: evCounts.source,
      test: evCounts.test,
      ci: evCounts.ci,
      manual: evCounts.manual,
    },
  };

  const legends = {
    status: Object.fromEntries(STATUS_ORDER.map((token) => [token, t(`legends.status.${token}`)])),
    route: Object.fromEntries(ROUTE_ORDER.map((token) => [token, t(`legends.route.${token}`)])),
    verification: Object.fromEntries(VERIFICATION_ORDER.map((token) => [token, t(`legends.verification.${token}`)])),
    evidence_levels: Object.fromEntries(EVIDENCE_LEVELS.map((token) => [token, t(`legends.evidence_levels.${token}`)])),
    evidence_types: Object.fromEntries(EVIDENCE_TYPE_ORDER.map((token) => [token, t(`legends.evidence_types.${token}`)])),
  };

  const payload = {
    schema_version: model.snapshot.schema_version,
    generator: 'book/docs-harness/generate.mjs',
    version: model.version,
    series: model.series,
    release_tag: model.tag,
    snapshot: {
      date: model.snap.date,
      source_commit: model.snap.source_commit,
      reference_pins: { ...model.snap.reference_pins },
    },
    scope: {
      api_family: model.scope.api_family,
      functions: [...model.scope.functions],
      traits: [...model.scope.traits],
      forms: [...model.scope.forms],
      public_classes: [...model.scope.public_classes],
      concrete_devices: [...model.scope.concrete_devices],
      completeness: model.scope.completeness,
      outside_scope: [...model.scope.outside_scope],
      version_source: model.scope.version_source,
      docs_base: model.scope.docs_base,
      site_base: model.scope.site_base,
      book_base: model.scope.book_base,
    },
    urls: {
      book: `${base}${indexPath()}`,
      machine_json: model.urls.json,
      docs_base: model.urls.docsBase,
      eigh_api: model.urls.api('eigh'),
      eigvalsh_api: model.urls.api('eigvalsh'),
      cpu_blas_detail: `${base}${indexPath()}/cpu-blas`,
    },
    closed_vocabularies: {
      status: [...STATUS_ORDER],
      route: [...ROUTE_ORDER],
      verification: [...VERIFICATION_ORDER],
      evidence_levels: [...EVIDENCE_LEVELS],
      evidence_types: [...EVIDENCE_TYPE_ORDER],
    },
    legends,
    presentation: {
      reviewed: 'partial',
      class_summary_policy:
        'Grouped CPU BLAS rows are summaries; class status, route, and verification can differ by backend: verification runtime-CI means at least one concrete backend runs the form in CI, while per-backend records are authoritative and KML exceptions still apply. API tables show class-level status/verification plain text; conditions are expanded in the prose notes, book pages, and records.',
      manual_evidence_policy:
        'Manual runs record host, device, driver, libraries, date, commit, commands, and outcomes for one configuration; runtime-manual is never promoted to runtime-CI.',
      grouping: {
        cpu_blas_runtime_ci: facts.runtimeCiText,
        cpu_blas_compile_only: facts.compileOnlyText,
        cpu_blas_not_verified: facts.notVerifiedText,
        accelerate_trigger: t('facts.accelerate_trigger'),
        manual_cuda: manualSummary(model, 'manual.cuda', t),
        manual_hip: manualSummary(model, 'manual.hip', t),
      },
    },
    counts,
    public_classes: publicClasses,
    aliases: model.aliases.map((alias) => ({
      name: alias.name,
      targets: [...alias.targets],
      note: t(alias.note_key),
      source_refs: [...alias.source_refs],
    })),
    devices,
    forms,
    records,
    evidence,
  };

  const canonical = `${JSON.stringify(payload, null, 2)}\n`;
  const checksum = sha256Hex(canonical);
  const document = {
    ...payload,
    checksum: {
      algorithm: 'sha256',
      target: CHECKSUM_TARGET,
      value: checksum,
    },
  };
  return { document, text: `${JSON.stringify(document, null, 2)}\n` };
}

export function verifyCapabilitiesText(text) {
  const issues = [];
  let parsed;
  try {
    parsed = JSON.parse(text);
  } catch (error) {
    return { ok: false, issues: [`capabilities.json is not valid JSON: ${error.message}`] };
  }
  const { checksum, ...rest } = parsed;
  if (!checksum || checksum.algorithm !== 'sha256' || typeof checksum.value !== 'string') {
    return { ok: false, issues: ['capabilities.json is missing the sha256 checksum record'] };
  }
  const canonical = `${JSON.stringify(rest, null, 2)}\n`;
  const actual = sha256Hex(canonical);
  if (actual !== checksum.value) {
    issues.push(`capabilities.json checksum mismatch: recorded ${checksum.value}, computed ${actual}`);
  }
  if (text !== `${JSON.stringify(parsed, null, 2)}\n`) {
    issues.push('capabilities.json is not formatted deterministically (two-space JSON with trailing newline)');
  }
  return { ok: issues.length === 0, issues, parsed };
}
