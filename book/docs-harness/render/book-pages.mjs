// Bilingual user-documentation pages for the device-support ledger.
//
// Pages are written as Markdown-first MDX: front matter, Markdown tables with
// plain-text captions/scope paragraphs, Markdown lists, links, and Docusaurus
// admonitions. No HTML table trees or JSX components are emitted; HTML is only
// acceptable if a future requirement cannot be expressed in Markdown.

import {
  mdCode,
  mdList,
  mdTable,
  sortByOrder,
  uniqueInOrder,
} from './common.mjs';
import {
  allFormIds,
  callFormsForDevice,
  classDevices,
  classFormSummary,
  classFor,
  cpuDeviceIds,
  EVIDENCE_TYPE_ORDER,
  evidenceIdsForRecords,
  oneRecord,
  recordsFor,
  ROUTE_ORDER,
  sortStatuses,
  VERIFICATION_ORDER,
} from './ledger.mjs';
import {
  backendShortLabel,
  conditionText,
  cpuBackendEvidenceItems,
  deviceConditionsForPage,
  evidenceCoverageItems,
  evidenceItemMd,
  formNotesForPage,
  functionIndexRows,
  gapItems,
  kmlExceptionItems,
  legendBlockMd,
  registerNotesMd,
  registerTableMd,
  snapshotItems,
  usedTokens,
} from './views.mjs';
export const BOOK_INDEX_ROUTE = '/reference/device-support';
export const BOOK_CAPABILITIES_LINK = 'pathname:///data/capabilities.json';

function h2(text, anchor) {
  return `## ${text} {#${anchor}}`;
}

function h3(text, anchor) {
  return `### ${text} {#${anchor}}`;
}

function caption(text) {
  return `**${text}**`;
}

function warnBlock(t) {
  return `:::warning\n${t('sections.generated_warning')}\n:::`;
}

function baseVars(model, t, page) {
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
    json_link: BOOK_CAPABILITIES_LINK,
    cpu_blas_link: page === 'index' ? './device-support/cpu-blas' : './cpu-blas',
  };
}

function bookDeviceLink(model, device) {
  if (device.role !== 'compute') return '#transfer-endpoint';
  const cls = classFor(model, device.class);
  const anchor = cls.label === 'CPU BLAS' ? 'backend-register' : 'device-register';
  return `./${cls.page_slug}#${anchor}`;
}

function bookClassLink(model, t, className, { anchor = null, prefix = './' } = {}) {
  const cls = classFor(model, className);
  return `[${t(`classes.${className}.label`)}](${prefix}${cls.page_slug}${anchor ? `#${anchor}` : ''})`;
}

function formCallForms(model, formId, deviceId = null) {
  return callFormsForDevice(model, formId, deviceId).join('; ');
}

function routeLegend(t, routes) {
  return legendBlockMd(t, { routes });
}

function pageWithMeta({ model, locale, t, slug, sidebarLabel, position, title, sections }) {
  const meta =
    locale === 'en'
      ? ['  ai_generated: true']
      : ['  ai_generated: translated', '  translated: en'];
  const frontMatter = [
    '---',
    `slug: "${slug}"`,
    `sidebar_label: "${sidebarLabel}"`,
    `sidebar_position: ${position}`,
    'rstsr_meta:',
    ...meta,
    `  date: "${model.snap.date}"`,
    `  rstsr_version: "${model.version}"`,
    '  reviewed: partial',
    '---',
  ];
  const head = [...frontMatter, '', warnBlock(t), '', `# ${title}`].join('\n');
  return [head, ...sections].join('\n\n').replace(/\n{3,}/g, '\n\n').trimEnd() + '\n';
}

function conditionsBlocks(model, t, cls, devices) {
  const deviceConditions = deviceConditionsForPage(model, cls.page_slug);
  const deviceItems = [
    ...deviceConditions.conditions.map((cond) => conditionText(model, t, cond)),
    ...deviceConditions.deviceBehaviors.map((key) => t(`behaviors.${key}`)),
  ];
  const formBlocks = allFormIds(model).map((formId) => {
    const { label, parts } = formNotesForPage(
      model,
      t,
      formId,
      devices.map((d) => d.id),
      deviceConditions.allDeviceBehaviors ?? deviceConditions.deviceBehaviors,
    );
    const head = `- ${mdCode(formId)} — ${label}`;
    if (!parts.length) return head;
    return `${head}\n${parts.map((part) => `  - ${part}`).join('\n')}`;
  });
  return [
    h2(t('conditions.heading'), 'conditions'),
    t('conditions.intro'),
    `**${t('conditions.device_conditions_heading')}**`,
    mdList(deviceItems.length ? deviceItems : [t('conditions.no_device_conditions')]),
    `**${t('conditions.form_conditions_heading')}**`,
    formBlocks.join('\n'),
  ];
}

function evidenceBlocks(model, t, records) {
  const ids = evidenceIdsForRecords(model, records);
  const sections = [
    h2(t('sections.evidence_coverage_heading'), 'evidence-coverage'),
    t('sections.evidence_coverage_intro'),
    mdList(evidenceCoverageItems(model, t, allFormIds(model), records.map((r) => r.device))),
    h2(t('sections.evidence_heading'), 'evidence'),
    t('sections.evidence_intro'),
  ];
  for (const type of EVIDENCE_TYPE_ORDER) {
    const typeIds = ids.filter((id) => model.evidenceMap.get(id)?.type === type);
    if (!typeIds.length) continue;
    const headingKey = {
      source: 'evidence_source_heading',
      test: 'evidence_test_heading',
      ci: 'evidence_ci_heading',
      manual: 'evidence_manual_heading',
    }[type];
    sections.push(h3(t(`sections.${headingKey}`), `evidence-${type}`));
    sections.push(typeIds.map((id) => evidenceItemMd(model, t, model.evidenceMap.get(id))).join('\n'));
  }
  return sections;
}

export function renderIndexPage(model, locale = 'en') {
  const t = model.t[locale];
  const vars = baseVars(model, t, 'index');
  const fnRows = functionIndexRows(model, t);
  const classHeaders = model.classes.map((cls) => bookClassLink(model, t, cls.label, { prefix: './device-support/' }));
  const fnTableRows = fnRows.map((row) => [
    `${mdCode(row.api)} / ${mdCode(`${row.api}_f`)}`,
    ...row.cells.map((cell) => cell.statuses.join('; ')),
  ]);
  const statuses = sortStatuses(uniqueInOrder(fnRows.flatMap((row) => row.cells.flatMap((cell) => cell.statuses))));
  const registerCaption = t('index.register_caption', vars);
  const sections = [
    t('index.intro', vars),
    h2(t('sections.snapshot_heading'), 'snapshot-and-scope'),
    t('index.snapshot_intro'),
    mdList(snapshotItems(model, t)),
    h2(t('sections.register_heading'), 'device-register'),
    t('index.register_intro'),
    registerTableMd(model, t, model.devices, {
      includeClass: true,
      mode: 'book',
      linkRows: true,
      linkPrefix: './device-support/',
      caption: registerCaption,
    }),
    h3(t('sections.register_notes_heading'), 'register-notes'),
    t('index.register_notes_intro'),
    registerNotesMd(model, t, model.devices),
    h2(t('sections.transfer_heading'), 'transfer-endpoint'),
    t('index.transfer_body'),
    h2(t('sections.function_index_heading'), 'function-device-index'),
    t('index.function_index_intro'),
    caption(t('index.function_index_caption', vars)),
    mdTable([t('labels.function'), ...classHeaders], fnTableRows),
    t('function_index_note'),
    legendBlockMd(t, { statuses }),
    h2(t('sections.gaps_heading'), 'known-gaps'),
    t('index.gaps_intro'),
    mdList(gapItems(model, t, 'book')),
    h2(t('sections.completeness_heading'), 'completeness'),
    t('index.completeness_intro'),
    t('index.completeness_fact', vars),
    t('sections.footer_note', vars),
  ];
  return pageWithMeta({
    model,
    locale,
    t,
    slug: BOOK_INDEX_ROUTE,
    sidebarLabel: t('index.sidebar_label'),
    position: 1,
    title: t('index.title'),
    sections,
  });
}

function registerSection(model, t, cls, devices, vars, { cpu = false } = {}) {
  const captionKey = cpu ? 'sections.backend_register_caption' : 'sections.register_caption';
  const introKey = cpu ? 'sections.backend_register_intro' : 'sections.register_intro';
  const headingKey = cpu ? 'sections.backend_register_heading' : 'sections.register_heading';
  const anchor = cpu ? 'backend-register' : 'device-register';
  return [
    h2(t(headingKey), anchor),
    t(introKey),
    registerTableMd(model, t, devices, { includeClass: false, mode: 'book', linkRows: false, caption: t(captionKey, { ...vars, class: t(`classes.${cls.label}.label`), device: devices[0].id }) }),
    registerNotesMd(model, t, devices),
  ];
}

function singleClassPage(model, locale, cls) {
  const t = model.t[locale];
  const vars = baseVars(model, t, 'class');
  const devices = classDevices(model, cls.label);
  const device = devices[0];
  const records = recordsFor(model, { devices: devices.map((d) => d.id) });
  const forms = allFormIds(model).map((formId) => {
    const record = oneRecord(model, formId, device.id);
    return [mdCode(formId), formCallForms(model, formId, device.id), record.status, record.route, record.verification];
  });
  const sections = [
    t(`classes.${cls.label}.intro`),
    ...registerSection(model, t, cls, devices, vars),
    h2(t('sections.forms_heading'), 'form-coverage'),
    t('sections.forms_intro'),
    caption(t('sections.forms_caption', { ...vars, class: t(`classes.${cls.label}.label`), device: device.id })),
    mdTable(
      [t('labels.form_key'), t('labels.call_forms'), t('labels.status'), t('labels.route'), t('labels.verification')],
      forms,
    ),
    legendBlockMd(t, usedTokens(records)),
    ...conditionsBlocks(model, t, cls, devices),
    ...evidenceBlocks(model, t, records),
    t('sections.footer_note', vars),
  ];
  return pageWithMeta({
    model,
    locale,
    t,
    slug: `/reference/device-support/${cls.page_slug}`,
    sidebarLabel: t(`classes.${cls.label}.label`),
    position: cls.position + 1,
    title: t(`classes.${cls.label}.label`),
    sections,
  });
}

function cpuPage(model, locale, cls) {
  const t = model.t[locale];
  const vars = baseVars(model, t, 'class');
  const devices = classDevices(model, cls.label);
  const records = recordsFor(model, { devices: devices.map((d) => d.id) });
  const backends = cpuDeviceIds(model);

  const formRows = allFormIds(model).map((formId) => {
    const form = model.formMap.get(formId);
    return [
      mdCode(formId),
      formCallForms(model, formId),
      classFormSummary(model, form.api, formId, cls.label).route,
    ];
  });
  const routeTokens = sortByOrder(
    uniqueInOrder(formRows.flatMap((row) => row[2].split('; '))),
    ROUTE_ORDER,
  );

  const statusRows = allFormIds(model).map((formId) => [
    mdCode(formId),
    ...backends.map((deviceId) => oneRecord(model, formId, deviceId).status),
  ]);
  const verificationRows = allFormIds(model).map((formId) => [
    mdCode(formId),
    ...backends.map((deviceId) => oneRecord(model, formId, deviceId).verification),
  ]);
  const shortHeaders = backends.map((deviceId) => backendShortLabel(deviceId));
  const backendColumns = t('sections.backend_columns', {
    columns: backends.map(mdCode).join(t('labels.list_separator')),
  });
  const statuses = sortStatuses(uniqueInOrder(records.map((r) => r.status)));
  const verifications = sortByOrder(uniqueInOrder(records.map((r) => r.verification)), VERIFICATION_ORDER);

  const sections = [
    t(`classes.${cls.label}.intro`),
    ...registerSection(model, t, cls, devices, vars, { cpu: true }),
    h2(t('sections.forms_heading'), 'form-coverage'),
    t('sections.cpu_forms_intro'),
    caption(t('sections.cpu_forms_caption', { ...vars, class: t(`classes.${cls.label}.label`) })),
    mdTable([t('labels.form_key'), t('labels.call_forms'), t('labels.route')], formRows),
    routeLegend(t, routeTokens),
    h2(t('sections.backend_status_heading'), 'backend-status'),
    t('sections.backend_status_intro'),
    backendColumns,
    caption(t('sections.backend_status_caption', { ...vars, class: t(`classes.${cls.label}.label`) })),
    mdTable([t('labels.form_key'), ...shortHeaders], statusRows),
    legendBlockMd(t, { statuses }),
    h2(t('sections.backend_verification_heading'), 'backend-verification'),
    t('sections.backend_verification_intro'),
    backendColumns,
    caption(t('sections.backend_verification_caption', { ...vars, class: t(`classes.${cls.label}.label`) })),
    mdTable([t('labels.form_key'), ...shortHeaders], verificationRows),
    legendBlockMd(t, { verifications }),
    h2(t('sections.backend_evidence_notes_heading'), 'backend-evidence'),
    t('sections.backend_evidence_notes_intro'),
    mdList(cpuBackendEvidenceItems(model, t)),
    t('sections.backend_evidence_note'),
    h2(t('sections.kml_exception_heading'), 'kml-exception'),
    t('sections.kml_exception_intro'),
    mdList(kmlExceptionItems(model, t)),
    ...conditionsBlocks(model, t, cls, devices),
    ...evidenceBlocks(model, t, records),
    t('sections.footer_note', vars),
  ];
  return pageWithMeta({
    model,
    locale,
    t,
    slug: `/reference/device-support/${cls.page_slug}`,
    sidebarLabel: t(`classes.${cls.label}.label`),
    position: cls.position + 1,
    title: t(`classes.${cls.label}.label`),
    sections,
  });
}

export function generatedBookFiles(model) {
  const files = new Map();
  const enRoot = 'book/docs/reference';
  const zhRoot = 'book/i18n/zh-hans/docusaurus-plugin-content-docs/current/reference';
  const category = (label, position) => `${JSON.stringify({ label, position }, null, 2)}\n`;
  files.set(`${enRoot}/_category_.json`, { content: category('Reference', 8), kind: 'category' });
  files.set(`${zhRoot}/_category_.json`, { content: category('参考', 8), kind: 'category' });
  files.set(`${enRoot}/device-support/_category_.json`, { content: category('Device support', 1), kind: 'category' });
  files.set(`${zhRoot}/device-support/_category_.json`, { content: category('设备支持', 1), kind: 'category' });

  for (const locale of ['en', 'zh-hans']) {
    const root = locale === 'en' ? enRoot : zhRoot;
    const t = model.t[locale];
    files.set(`${root}/device-support/index.mdx`, {
      content: renderIndexPage(model, locale),
      kind: 'book-page',
    });
    for (const cls of model.classes) {
      const content =
        cls.label === 'CPU BLAS'
          ? cpuPage(model, locale, cls)
          : singleClassPage(model, locale, cls);
      files.set(`${root}/device-support/${cls.page_slug}.mdx`, {
        content,
        kind: 'book-page',
      });
    }
  }
  return files;
}
