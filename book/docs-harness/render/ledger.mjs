// Loads the checked-in capability ledger and derives the facts shared by every
// renderer and validator. Nothing here reads wall-clock time or ambient HEAD.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadLocale, createT, mdCode, uniqueInOrder, sortByOrder } from './common.mjs';
import { readWorkspaceVersion, publicSeries, releaseTagName, REPO_ROOT } from '../workspace-release.mjs';

export const HARNESS_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
export const DATA_DIR = path.join(HARNESS_DIR, 'data');

export const STATUS_ORDER = ['implemented', 'conditional', 'not implemented', 'not applicable'];
export const ROUTE_ORDER = ['specialized', 'composed', 'generic', 'fallback chain', 'emulated', 'none'];
export const VERIFICATION_ORDER = ['runtime-CI', 'runtime-manual', 'host-CI-only', 'compile-only', 'not verified'];
export const EVIDENCE_TYPE_ORDER = ['source', 'test', 'ci', 'manual'];
export const EVIDENCE_LEVELS = ['runtime-CI', 'host-CI-only', 'compile-only'];
export const API_ORDER = ['eigh', 'eigvalsh'];

export function readJson(dataDir, name) {
  return JSON.parse(fs.readFileSync(path.join(dataDir, name), 'utf8'));
}

export function buildModel({ rootDir = REPO_ROOT, dataDir = DATA_DIR } = {}) {
  const version = readWorkspaceVersion(rootDir);
  const snapshot = readJson(dataDir, 'snapshot.json');
  const devicesData = readJson(dataDir, 'devices.json');
  const ledger = readJson(dataDir, 'eigh.json');
  const localeData = {
    en: loadLocale('en'),
    'zh-hans': loadLocale('zh-hans'),
  };
  const model = {
    rootDir,
    version,
    series: publicSeries(version),
    tag: releaseTagName(version),
    snapshot,
    devicesData,
    ledger,
    localeData,
    t: {
      en: createT(localeData.en),
      'zh-hans': createT(localeData['zh-hans']),
    },
    forms: ledger.forms,
    formMap: new Map(ledger.forms.map((f) => [f.id, f])),
    records: ledger.records,
    recordMap: new Map(ledger.records.map((r) => [r.id, r])),
    evidence: ledger.evidence,
    evidenceMap: new Map(ledger.evidence.map((e) => [e.id, e])),
    classes: devicesData.public_classes,
    classByLabel: new Map(devicesData.public_classes.map((c) => [c.label, c])),
    classBySlug: new Map(devicesData.public_classes.map((c) => [c.page_slug, c])),
    devices: devicesData.devices,
    deviceMap: new Map(devicesData.devices.map((d) => [d.id, d])),
    aliases: devicesData.aliases,
  };
  const scope = snapshot.scope;
  const base = scope.book_base.replace(/\/+$/, '');
  const siteBase = scope.site_base.replace(/\/+$/, '');
  const docsBase = scope.docs_base.replace(/\/+$/, '');
  model.scope = scope;
  model.snap = snapshot.snapshot;
  model.urls = {
    docsBase,
    siteBase,
    bookBase: base,
    json: `${siteBase}/data/capabilities.json`,
    book(route = '') {
      return `${base}${route}`;
    },
    // Docusaurus serves user docs under /docs/ (routeBasePath: 'docs').
    route(route = '') {
      return `/docs${route}`;
    },
    deviceDocs(device) {
      const d = typeof device === 'string' ? model.deviceMap.get(device) : device;
      return `${docsBase}/${d.crate}/${version}/${d.docs_rs_path}`;
    },
    api(api) {
      return `${docsBase}/rstsr/${version}/rstsr/prelude/linalg/fn.${api}.html#device-support`;
    },
    orderSemantics() {
      return `${docsBase}/rstsr/${version}/rstsr/order_semantics/index.html`;
    },
  };
  return model;
}

export function classFor(model, className) {
  const cls = model.classByLabel.get(className);
  if (!cls) throw new Error(`unknown public device class ${JSON.stringify(className)}`);
  return cls;
}

export function classDevices(model, className) {
  return classFor(model, className).device_ids.map((id) => model.deviceMap.get(id));
}

export function classSlug(model, className) {
  return classFor(model, className).page_slug;
}

export function indexPath() {
  return '/reference/device-support';
}

export function classBySlug(model, slug) {
  const cls = model.classBySlug.get(slug);
  if (!cls) throw new Error(`unknown device-support page slug ${JSON.stringify(slug)}`);
  return cls;
}

export function formsForApi(model, api) {
  return model.forms.filter((f) => f.api === api);
}

export function formsForApiIds(model, api) {
  return formsForApi(model, api).map((f) => f.id);
}

export function allFormIds(model) {
  return model.forms.map((f) => f.id);
}

export function callFormsForDevice(model, formId, deviceId = null) {
  const form = model.formMap.get(formId);
  if (!form) throw new Error(`unknown form ${formId}`);
  if (deviceId && form.device_call_forms?.[deviceId]) return form.device_call_forms[deviceId];
  return form.call_forms;
}

export function recordsFor(model, filter = {}) {
  return model.records.filter((r) => {
    if (filter.api && r.api !== filter.api) return false;
    if (filter.form && r.form !== filter.form) return false;
    if (filter.device && r.device !== filter.device) return false;
    if (filter.className && r.device_class !== filter.className) return false;
    if (filter.devices && !filter.devices.includes(r.device)) return false;
    return true;
  });
}

export function oneRecord(model, form, device) {
  const r = model.recordMap.get(`${form}@${device}`);
  if (!r) throw new Error(`missing ledger record ${form}@${device}`);
  return r;
}

export function faerGapForms(model, api) {
  return formsForApiIds(model, api).filter((form) => {
    const r = oneRecord(model, form, 'DeviceFaer');
    return r.status !== 'implemented' || r.route === 'none';
  });
}

export function kmlGapForms(model) {
  return allFormIds(model).filter((form) => {
    const r = oneRecord(model, form, 'DeviceKML');
    return r.status === 'not implemented';
  });
}

export function kml2dForms(model) {
  return allFormIds(model).filter((form) => {
    const r = oneRecord(model, form, 'DeviceKML');
    return r.behavior.includes('kml_discard_eigenvectors');
  });
}

export function cpuDeviceIds(model) {
  return classFor(model, 'CPU BLAS').device_ids;
}

export function cpuBackendEntries(model, verification) {
  return cpuDeviceIds(model)
    .map((device) => ({
      device,
      forms: allFormIds(model).filter((form) => oneRecord(model, form, device).verification === verification),
    }))
    .filter((entry) => entry.forms.length > 0);
}

export function cpuUniverse(model) {
  const all = allFormIds(model);
  const builders = all.filter((form) => form.endsWith('.builder'));
  const kmlGaps = new Set(kmlGapForms(model));
  return {
    all,
    builders,
    nonBuilder: all.filter((form) => !form.endsWith('.builder')),
    kmlCompile: all.filter((form) => !kmlGaps.has(form)),
  };
}

function sameSet(a, b) {
  if (a.length !== b.length) return false;
  const set = new Set(a);
  return b.every((x) => set.has(x));
}

export function formsQualifier(model, device, forms, t, universe = cpuUniverse(model)) {
  if (sameSet(forms, universe.all)) return t('facts.all_forms');
  if (sameSet(forms, universe.nonBuilder)) return t('facts.non_builder_forms');
  if (sameSet(forms, universe.builders)) return t('facts.builder_forms');
  if (universe.kmlCompile && sameSet(forms, universe.kmlCompile)) return t('facts.kml_compile_only');
  return forms.map(mdCode).join(', ');
}

export function formatBackendEntries(model, entries, t, universe = cpuUniverse(model)) {
  return entries
    .map(({ device, forms }) => `${mdCode(device)} (${formsQualifier(model, device, forms, t, universe)})`)
    .join(t('labels.list_separator'));
}

export function cpuFacts(model, t) {
  const universe = cpuUniverse(model);
  const runtimeCi = cpuBackendEntries(model, 'runtime-CI');
  const compileOnly = cpuBackendEntries(model, 'compile-only');
  const notVerified = cpuBackendEntries(model, 'not verified');
  return {
    universe,
    runtimeCi,
    compileOnly,
    notVerified,
    runtimeCiText: formatBackendEntries(model, runtimeCi, t, universe),
    compileOnlyText: formatBackendEntries(model, compileOnly, t, universe),
    notVerifiedText: formatBackendEntries(model, notVerified, t, universe),
  };
}

export function formatFormList(model, forms) {
  return forms.map(mdCode).join(', ');
}

export function manualSummary(model, manualId, t) {
  const ev = model.evidenceMap.get(manualId);
  if (!ev || ev.type !== 'manual') throw new Error(`manual evidence ${manualId} is missing`);
  const o = ev.outcome;
  const vars = {
    date: ev.date,
    host: ev.host,
    device: ev.device,
    commit: mdCode(ev.commit.slice(0, 8)),
    entry_eigh: o.entry_eigh.passed,
    entry_eigvalsh: o.entry_eigvalsh.passed,
    entries_passed: o.linalg_entries.passed,
    entries_defined: o.linalg_entries.defined,
    gated_out: o.linalg_entries.gated_out,
  };
  if (manualId === 'manual.hip') {
    vars.manifest = o.eigh_manifest.passed;
    return t('manual.summary.hip', vars);
  }
  return t('manual.summary.cuda', vars);
}

export function manualOutcomeParts(model, manualId, t) {
  const ev = model.evidenceMap.get(manualId);
  const o = ev.outcome;
  const parts = [
    t('manual.outcome.entry_eigh', { passed: o.entry_eigh.passed }),
    t('manual.outcome.entry_eigvalsh', { passed: o.entry_eigvalsh.passed }),
    t('manual.outcome.linalg_entries', {
      passed: o.linalg_entries.passed,
      defined: o.linalg_entries.defined,
      gated_out: o.linalg_entries.gated_out,
    }),
  ];
  if (o.eigh_manifest) {
    parts.push(t('manual.outcome.eigh_manifest', { passed: o.eigh_manifest.passed }));
  }
  return parts;
}

export function evidenceIdsForRecords(model, records, order = model.evidence) {
  const referenced = new Set();
  for (const r of records) for (const id of r.evidence) referenced.add(id);
  return order.filter((e) => referenced.has(e.id)).map((e) => e.id);
}

export function evidenceIdsForFormOnDevices(model, form, devices) {
  const records = recordsFor(model, { form, devices });
  return evidenceIdsForRecords(model, records);
}

export function sortStatuses(statuses) {
  return sortByOrder(uniqueInOrder(statuses), STATUS_ORDER);
}

export function functionDeviceStatuses(model, api, className) {
  const records = recordsFor(model, { api, className });
  return sortStatuses(records.map((r) => r.status));
}

export function classFormSummary(model, api, formId, className) {
  const records = recordsFor(model, { api, form: formId, className });
  if (records.length === 0) throw new Error(`no records for ${formId} in class ${className}`);
  if (className === 'CPU BLAS') {
    const statuses = uniqueInOrder(records.map((r) => r.status));
    // Grouped summary: a class row must stay compact. Mixed implementation
    // stays visible as implemented/not implemented, and verification is the
    // strongest level reached by any backend (runtime-CI when one runs in CI).
    let status;
    if (statuses.length === 1) status = statuses[0];
    else if (statuses.includes('implemented')) status = 'implemented';
    else status = statuses.join('; ');
    const routes = sortByOrder(uniqueInOrder(records.map((r) => r.route)), ROUTE_ORDER);
    const route = routes.join('; ');
    const verification = records.some((r) => r.verification === 'runtime-CI') ? 'runtime-CI' : records[0].verification;
    return {
      status,
      route,
      verification,
      records,
      exceptions: records.filter(
        (r) => r.status !== status || r.route !== route || r.verification !== verification,
      ),
    };
  }
  const r = records[0];
  return { status: r.status, route: r.route, verification: r.verification, records, exceptions: [] };
}

export function deviceNote(model, t, device) {
  if (!device.note_key) return null;
  return t(device.note_key);
}
