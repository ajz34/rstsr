// Shared Markdown renderers for capability tables, legends, conditions,
// evidence, and the register. API blocks, the facade page, and the bilingual
// book pages consume the same derived facts.

import {
  mdCode,
  mdCodeList,
  mdList,
  mdTable,
  uniqueInOrder,
  sortByOrder,
} from './common.mjs';
import {
  classFor,
  classSlug,
  cpuFacts,
  deviceNote,
  evidenceIdsForFormOnDevices,
  evidenceIdsForRecords,
  formatFormList,
  functionDeviceStatuses,
  indexPath,
  kml2dForms,
  kmlGapForms,
  manualOutcomeParts,
  manualSummary,
  recordsFor,
  sortStatuses,
  cpuDeviceIds,
  cpuUniverse,
  formsQualifier,
  ROUTE_ORDER,
  VERIFICATION_ORDER,
} from './ledger.mjs';

function linkUrls(model, mode) {
  if (mode === 'book') {
    return {
      book_link: './device-support',
      json_link: 'pathname:///data/capabilities.json',
      cpu_blas_link: './device-support/cpu-blas',
    };
  }
  return {
    book_link: model.urls.book(indexPath()),
    json_link: model.urls.json,
    cpu_blas_link: model.urls.book(`${indexPath()}/cpu-blas`),
  };
}

export function backendShortLabel(deviceId) {
  return deviceId.replace(/^Device/, '');
}

function classLinkMd(model, t, className, { anchor = null, mode = 'absolute' } = {}) {
  const cls = classFor(model, className);
  const anchorPart = anchor ? `#${anchor}` : '';
  const url =
    mode === 'book'
      ? `./${cls.page_slug}${anchorPart}`
      : model.urls.book(`${indexPath()}/${cls.page_slug}${anchorPart}`);
  return `[${t(`classes.${className}.label`)}](${url})`;
}

function registerAnchorForClass(className) {
  return className === 'CPU BLAS' ? 'backend-register' : 'device-register';
}

function deviceRowLink(model, device) {
  if (device.role !== 'compute') return model.urls.route(`${indexPath()}#transfer-endpoint`);
  return model.urls.route(`${indexPath()}/${classSlug(model, device.class)}#${registerAnchorForClass(device.class)}`);
}

function docsLinkMd(model, device) {
  return `[docs.rs](${model.urls.deviceDocs(device)})`;
}

function featuresCellMd(device, t) {
  return device.features
    .map((f) => {
      const feats = f.features.length ? f.features.map(mdCode).join(', ') : t('features.none');
      return `${mdCode(f.crate)}: ${feats}`;
    })
    .join('; ');
}

export function snapshotItems(model, t) {
  const scope = model.scope;
  const functions = scope.functions.map(mdCode).join(t('labels.list_separator'));
  const traits = scope.traits.map(mdCode).join(t('labels.list_separator'));
  const forms = model.forms.length;
  const devices = model.devices.length;
  const records = model.records.length;
  const outside = t('index.outside_scope_text');
  return [
    t('snapshot.version', { version: mdCode(model.version) }),
    t('snapshot.series', { series: mdCode(model.series) }),
    t('snapshot.date', { date: model.snap.date }),
    t('snapshot.commit', { commit: mdCode(model.snap.source_commit) }),
    t('snapshot.pins', { numpy: mdCode(model.snap.reference_pins.numpy), array_api: mdCode(model.snap.reference_pins.array_api) }),
    t('snapshot.scope', { functions, traits, forms, devices }),
    t('snapshot.completeness', { forms, devices, records, outside }),
    t('snapshot.review'),
  ];
}

export function usedTokens(records) {
  return {
    statuses: sortStatuses(records.map((r) => r.status)),
    routes: sortByOrder(uniqueInOrder(records.map((r) => r.route)), ROUTE_ORDER),
    verifications: sortByOrder(uniqueInOrder(records.map((r) => r.verification)), VERIFICATION_ORDER),
  };
}

export function legendBlockMd(t, { statuses = [], routes = [], verifications = [] }) {
  const blocks = [];
  const add = (headingKey, groupKey, tokens) => {
    if (tokens.length === 0) return;
    blocks.push(`**${t(`legends.headings.${headingKey}`)}**\n\n${mdList(tokens.map((token) => `${token}: ${t(`legends.${groupKey}.${token}`)}`))}`);
  };
  add('status', 'status', statuses);
  add('route', 'route', routes);
  add('verification', 'verification', verifications);
  return blocks.join('\n\n');
}

function captionLine(text) {
  return `**${text}**`;
}

export function registerTableMd(
  model,
  t,
  devices,
  { includeClass = true, caption, mode = 'absolute', linkRows = false, linkPrefix = './' },
) {
  const headers = [
    t('labels.concrete_device'),
    ...(includeClass ? [t('labels.device_class')] : []),
    t('labels.crate'),
    t('labels.features'),
    t('labels.runtime'),
    t('labels.docs'),
  ];
  const rows = devices.map((device) => {
    const cls = device.class;
    const classCell =
      device.role === 'compute'
        ? mode === 'book'
          ? `[${t(`classes.${cls}.label`)}](${linkPrefix}${classSlug(model, cls)})`
          : classLinkMd(model, t, cls)
        : `[${t('classes.transfer.label')}](${mode === 'book' ? '#transfer-endpoint' : model.urls.book(`${indexPath()}#transfer-endpoint`)})`;
    const rowLink =
      mode === 'book'
        ? device.role === 'compute'
          ? `${linkPrefix}${cls ? classSlug(model, cls) : ''}#${registerAnchorForClass(cls)}`
          : '#transfer-endpoint'
        : deviceRowLink(model, device);
    return [
      linkRows ? `[${mdCode(device.id)}](${rowLink})` : mdCode(device.id),
      ...(includeClass ? [classCell] : []),
      mdCode(device.crate),
      featuresCellMd(device, t),
      t(`runtimes.${device.runtime_key}`),
      docsLinkMd(model, device),
    ];
  });
  return `${caption ? `${captionLine(caption)}\n\n` : ''}${mdTable(headers, rows)}`;
}

function registerNotesData(model, t, devices) {
  const deviceIds = new Set(devices.map((d) => d.id));
  const deviceBullets = devices.map((device) => {
    const note = deviceNote(model, t, device) ?? '';
    const refs = device.source_refs.map(mdCode).join(t('labels.list_separator'));
    return t('register.device_bullet', { device: mdCode(device.id), note, source_refs: refs });
  });
  const featureGroups = [];
  for (const device of devices) {
    if (!device.feature_note_key) continue;
    let group = featureGroups.find((g) => g.key === device.feature_note_key);
    if (!group) {
      group = { key: device.feature_note_key, devices: [] };
      featureGroups.push(group);
    }
    group.devices.push(device.id);
  }
  const featureBullets = featureGroups.map((group) =>
    t('register.feature_bullet', {
      devices: group.devices.map(mdCode).join(t('labels.list_separator')),
      note: t(group.key),
    }),
  );
  const aliasBullets = model.aliases
    .filter((alias) => alias.targets.some((target) => deviceIds.has(target)))
    .map((alias) => {
      const targets = alias.targets.map(mdCode).join(t('labels.list_separator'));
      return t('register.alias_bullet', { name: mdCode(alias.name), targets, note: t(alias.note_key) });
    });
  return { deviceBullets, featureBullets, aliasBullets };
}

export function registerNotesMd(model, t, devices) {
  const { deviceBullets, featureBullets, aliasBullets } = registerNotesData(model, t, devices);
  const blocks = [`**${t('labels.device_notes')}**\n\n${mdList(deviceBullets)}`];
  if (featureBullets.length) blocks.push(`**${t('labels.feature_notes')}**\n\n${mdList(featureBullets)}`);
  if (aliasBullets.length) blocks.push(`**${t('labels.aliases')}**\n\n${mdList(aliasBullets)}`);
  return blocks.join('\n\n');
}

// ---------- Conditions ----------

const SINGLE_DEVICE_CONDITION_KINDS = [
  'feature',
  'runtime',
  'dtype',
  'layout',
  'platform',
  'runtime-trigger',
  'evidence-context',
  'compute-policy',
  'failure-policy',
  'manual-evidence',
];

const CPU_DEVICE_CONDITION_KINDS = [
  'dtype',
  'layout',
  'platform',
  'runtime-trigger',
  'evidence-context',
];

const FORM_CONDITION_KINDS = ['shape', 'driver-standard', 'driver-generalized'];

function devicesList(t, deviceIds) {
  return deviceIds.map(mdCode).join(t('labels.list_separator'));
}

function driversText(t, values) {
  const parts = values.map((value, index) =>
    index === 0 && values.length > 1 ? `${mdCode(value)}${t('labels.default_driver')}` : mdCode(value),
  );
  return parts.join(t('labels.list_separator'));
}

export function conditionText(model, t, cond) {
  switch (cond.kind) {
    case 'feature':
      return t('conditions.feature', { crate: mdCode(cond.crate), values: mdCodeList(cond.values) });
    case 'runtime':
      return t('conditions.runtime', { runtime: t(`runtimes.${cond.value}`) });
    case 'dtype':
      return t('conditions.dtype', { values: mdCodeList(cond.values) });
    case 'shape':
      return t('conditions.shape', { shape: t(`condition_values.shape.${cond.value}`) });
    case 'layout':
      return t('conditions.layout', { layout: t(`condition_values.layout.${cond.value}`) });
    case 'platform':
      return t('conditions.platform', { platform: t(`condition_values.platform.${cond.value}`) });
    case 'runtime-trigger':
      return t('conditions.runtime-trigger', { trigger: t(`condition_values.runtime-trigger.${cond.value}`) });
    case 'evidence-context':
      return t('conditions.evidence-context', { context: t(`condition_values.evidence-context.${cond.value}`) });
    case 'compute-policy':
      return t('conditions.compute-policy', { policy: t(`condition_values.compute-policy.${cond.value}`) });
    case 'failure-policy':
      return t('conditions.failure-policy', { policy: t(`condition_values.failure-policy.${cond.value}`) });
    case 'driver-standard':
      return t('conditions.driver-standard', { drivers: driversText(t, cond.values) });
    case 'driver-generalized':
      return t('conditions.driver-generalized', { drivers: driversText(t, cond.values) });
    case 'manual-evidence': {
      const ev = model.evidenceMap.get(cond.evidence);
      return t('conditions.manual-evidence', { date: ev.date, commit: mdCode(ev.commit.slice(0, 8)) });
    }
    default:
      throw new Error(`unknown condition kind ${JSON.stringify(cond.kind)}`);
  }
}

function scopeText(t, text, deviceIds) {
  return t('conditions.scoped', { text, scope: t('conditions.applies_to', { devices: devicesList(t, deviceIds) }) });
}

function groupRecordsByKey(records, keyFn) {
  const groups = [];
  for (const record of records) {
    const key = keyFn(record);
    if (key === null || key === undefined) continue;
    let group = groups.find((g) => g.key === key);
    if (!group) {
      group = { key, records: [] };
      groups.push(group);
    }
    group.records.push(record);
  }
  return groups;
}

export function deviceConditionsForPage(model, slug) {
  const cls = model.classBySlug.get(slug);
  const devices = cls.device_ids;
  const records = recordsFor(model, { devices });
  const kinds = slug === 'cpu-blas' ? CPU_DEVICE_CONDITION_KINDS : SINGLE_DEVICE_CONDITION_KINDS;
  const conditions = [];
  const seen = new Set();
  for (const r of records) {
    for (const c of r.conditions) {
      if (!kinds.includes(c.kind)) continue;
      const key = JSON.stringify(c);
      if (seen.has(key)) continue;
      seen.add(key);
      conditions.push(c);
    }
  }
  const firstBehaviors = records[0]?.behavior ?? [];
  // Compute/failure policies are already rendered from their structured
  // conditions; do not repeat the matching behavior prose device-wide.
  const policyBehaviorKeys = new Set(['cuda_compute_policy', 'hip_compute_policy', 'shared_failure_policy']);
  const allDeviceBehaviors = firstBehaviors.filter((key) => records.every((r) => r.behavior.includes(key)));
  const deviceBehaviors = allDeviceBehaviors.filter((key) => !policyBehaviorKeys.has(key));
  return { conditions, deviceBehaviors, allDeviceBehaviors, records, devices };
}

export function formNotesForPage(model, t, formId, deviceIds, deviceBehaviorKeys) {
  const form = model.formMap.get(formId);
  const records = recordsFor(model, { form: formId, devices: deviceIds });
  const parts = [];

  // Reasons (gaps and refusals), scoped when only some devices are affected.
  const reasonGroups = groupRecordsByKey(records, (r) => r.reason);
  for (const group of reasonGroups) {
    const text = t(`reasons.${group.key}`, { api: mdCode(form.api) });
    const allHave = records.every((r) => r.reason === group.key);
    parts.push(allHave ? text : scopeText(t, text, group.records.map((r) => r.device)));
  }

  // Shape and builder-driver conditions (device-wide conditions are above).
  const conditionKinds = uniqueInOrder([
    ...FORM_CONDITION_KINDS,
    ...records.flatMap((r) => r.conditions.map((c) => c.kind)).filter((k) => !SINGLE_DEVICE_CONDITION_KINDS.includes(k) && !CPU_DEVICE_CONDITION_KINDS.includes(k)),
  ]).filter((k) => !['feature', 'runtime', 'dtype', 'layout', 'platform', 'runtime-trigger', 'evidence-context', 'compute-policy', 'failure-policy', 'manual-evidence'].includes(k));
  for (const kind of conditionKinds) {
    const groups = [];
    for (const r of records) {
      for (const c of r.conditions) {
        if (c.kind !== kind) continue;
        const key = JSON.stringify(c);
        let group = groups.find((g) => g.key === key);
        if (!group) {
          group = { key, condition: c, devices: [] };
          groups.push(group);
        }
        if (!group.devices.includes(r.device)) group.devices.push(r.device);
      }
    }
    for (const group of groups) {
      const text = conditionText(model, t, group.condition);
      const allHave = records.every((r) => r.conditions.some((c) => JSON.stringify(c) === group.key));
      parts.push(allHave ? text : scopeText(t, text, group.devices));
    }
  }

  // Route details, grouped by route detail so backend-specific routes stay scoped.
  const routeGroups = [];
  for (const r of records) {
    if (!r.route_detail) continue;
    let group = routeGroups.find((g) => g.key === r.route_detail);
    if (!group) {
      group = { key: r.route_detail, devices: [] };
      routeGroups.push(group);
    }
    if (!group.devices.includes(r.device)) group.devices.push(r.device);
  }
  for (const group of routeGroups) {
    const text = t(`route_details.${group.key}`);
    const allHave = records.every((r) => r.route_detail === group.key);
    parts.push(allHave ? text : scopeText(t, text, group.devices));
  }

  // Form-level behaviors, excluding the device-wide behaviors shown above.
  const behaviorKeys = uniqueInOrder(records.flatMap((r) => r.behavior)).filter((key) => !deviceBehaviorKeys.includes(key));
  for (const key of behaviorKeys) {
    const devicesWith = records.filter((r) => r.behavior.includes(key)).map((r) => r.device);
    const text = t(`behaviors.${key}`);
    const allHave = records.every((r) => r.behavior.includes(key));
    parts.push(allHave ? text : scopeText(t, text, devicesWith));
  }

  return { form, label: t(`forms.${formId}.label`), parts };
}

export function evidenceCoverageItems(model, t, formIds, deviceIds) {
  const items = [];
  for (const formId of formIds) {
    const ids = evidenceIdsForFormOnDevices(model, formId, deviceIds);
    if (ids.length === 0) continue;
    items.push(
      t('conditions.evidence_coverage_item', {
        form_key: mdCode(formId),
        evidence_ids: ids.map(mdCode).join(t('labels.list_separator')),
      }),
    );
  }
  return items;
}

export function cpuBackendEvidenceItems(model, t) {
  const universe = cpuUniverse(model);
  const allRecords = recordsFor(model, { devices: cpuDeviceIds(model) });
  return cpuDeviceIds(model).map((device) => {
    const records = allRecords.filter((r) => r.device === device);
    const groups = [];
    for (const verification of VERIFICATION_ORDER) {
      const forms = records.filter((r) => r.verification === verification).map((r) => r.form);
      if (forms.length) groups.push({ verification, forms });
    }
    const breakdown = groups
      .map((g) =>
        t('backend_evidence.entry', {
          verification: g.verification,
          forms: formsQualifier(model, device, g.forms, t, universe),
        }),
      )
      .join(t('labels.clause_separator'));
    const ids = evidenceIdsForRecords(model, records);
    return t('backend_evidence.bullet', {
      device: mdCode(device),
      breakdown,
      evidence_label: t('labels.evidence'),
      evidence_ids: ids.map(mdCode).join(t('labels.list_separator')),
    });
  });
}

export function kmlExceptionItems(model, t) {
  const sep = t('labels.list_separator');
  const gapForms = kmlGapForms(model).map(mdCode).join(sep);
  const twoD = kml2dForms(model).map(mdCode).join(sep);
  const kmlRecords = recordsFor(model, { device: 'DeviceKML' });
  return [
    `${t('reasons.kml_stacked_refused')} (${gapForms})`,
    `${t('behaviors.kml_discard_eigenvectors')} (${twoD})`,
    t('behaviors.kml_builder_no_eigenvectors'),
    t('sections.kml_exception_verification'),
    `${t('labels.evidence')}: ${evidenceIdsForRecords(model, kmlRecords).map(mdCode).join(sep)}`,
  ];
}

// ---------- Evidence ----------

export function evidenceCounts(model) {
  const counts = { total: model.evidence.length, source: 0, test: 0, ci: 0, manual: 0 };
  for (const ev of model.evidence) counts[ev.type] += 1;
  return counts;
}

function evidenceItemData(model, t, ev) {
  const title = t(`evidence.${ev.id}.title`);
  const scope = t(`evidence.${ev.id}.scope`);
  const data = { id: ev.id, type: ev.type, title, scope, fields: [], commands: ev.commands ?? [], paths: ev.paths ?? [] };
  if (ev.paths?.length) {
    data.fields.push({
      key: 'paths',
      label: ev.type === 'test' ? t('labels.test_paths') : t('labels.source_paths'),
      value: ev.paths.map(mdCode).join(t('labels.list_separator')),
    });
  }
  if (ev.workflow) {
    data.fields.push({ key: 'workflow', label: t('labels.workflow'), value: mdCode(ev.workflow) });
  }
  if (ev.verification) {
    data.fields.push({ key: 'level', label: t('labels.evidence_level'), value: ev.verification, plain: true });
  }
  if (ev.type === 'manual') {
    data.fields.push({ key: 'verification', label: t('labels.verification'), value: 'runtime-manual', plain: true });
    data.fields.push({ key: 'host', label: t('labels.host'), value: ev.host, plain: true });
    data.fields.push({ key: 'device', label: t('labels.device'), value: ev.device, plain: true });
    data.fields.push({ key: 'driver', label: t('labels.driver'), value: ev.driver, plain: true });
    data.libraries = Object.entries(ev.libraries).map(([key, value]) => ({
      label: t(`manual.library_labels.${key}`),
      value,
    }));
    data.fields.push({ key: 'date', label: t('labels.date'), value: ev.date, plain: true });
    data.fields.push({ key: 'commit', label: t('labels.commit'), value: mdCode(ev.commit) });
    data.outcomes = manualOutcomeParts(model, ev.id, t);
  }
  return data;
}

export function evidenceItemMd(model, t, ev) {
  const data = evidenceItemData(model, t, ev);
  const lines = [`- \`${ev.id}\` — **${data.title}**. ${data.scope}`];
  for (const field of data.fields) {
    if (field.plain) lines.push(`  - ${field.label}: ${field.value}`);
    else lines.push(`  - ${field.label}: ${field.value}`);
  }
  if (data.libraries?.length) {
    lines.push(`  - ${t('labels.libraries')}:`);
    for (const lib of data.libraries) lines.push(`    - ${lib.label}: \`${lib.value}\``);
  }
  if (data.commands.length) {
    lines.push(`  - ${t('labels.commands')}:`);
    for (const cmd of data.commands) lines.push(`    - \`${cmd}\``);
  }
  if (data.outcomes?.length) {
    lines.push(`  - ${t('labels.outcome')}:`);
    for (const o of data.outcomes) lines.push(`    - ${o}`);
  }
  return lines.join('\n');
}

// ---------- Gaps / notes ----------

export function gapItems(model, t, mode) {
  const links = linkUrls(model, mode);
  const facts = cpuFacts(model, t);
  const vars = {
    ...links,
    runtime_ci: facts.runtimeCiText,
    compile_only: facts.compileOnlyText,
    accelerate_trigger: t('facts.accelerate_trigger'),
    kml_2d_forms: formatFormList(model, kml2dForms(model)),
    manual_cuda_summary: manualSummary(model, 'manual.cuda', t),
    manual_hip_summary: manualSummary(model, 'manual.hip', t),
  };
  return ['serial', 'faer', 'cpu_blas', 'kml', 'cuda', 'hip', 'transfer', 'evidence'].map((key) =>
    t(`gaps.${key}`, vars),
  );
}

export function functionIndexRows(model, t) {
  return ['eigh', 'eigvalsh'].map((api) => ({
    api,
    cells: model.classes.map((cls) => ({
      className: cls.label,
      statuses: functionDeviceStatuses(model, api, cls.label),
    })),
  }));
}
