// Shared summary projections for rustdoc: the API `# Device support` blocks
// and the `rstsr::device_support` facade page. Both summarize availability,
// status, verification and important exceptions per public device class and
// link the form-level book detail pages and machine JSON. They intentionally do
// not repeat per-form routes, evidence ids, ledger counts, manual logs, or
// legends; those live in the book detail pages and capabilities.json.

import { mdTable } from './common.mjs';
import { formsForApi, indexPath, recordsFor } from './ledger.mjs';

const CLASS_FORM_KEY = {
  Faer: 'faer',
  'CPU BLAS': 'cpu',
  CUDA: 'gpu',
  HIP: 'gpu',
};

const VERIFICATION_PRECEDENCE = ['runtime-CI', 'runtime-manual', 'host-CI-only', 'compile-only', 'not verified'];

export function summaryRowKey(className) {
  return CLASS_FORM_KEY[className] ?? null;
}

export function availableSummaryForms(model, api, className) {
  const records = recordsFor(model, { api, className });
  return formsForApi(model, api)
    .map((form) => form.id)
    .filter((formId) => records.some((record) => record.form === formId && ['implemented', 'conditional'].includes(record.status)));
}

export function summaryRows(model, api) {
  const t = model.t.en;
  return model.classes.map((cls) => {
    const availableForms = availableSummaryForms(model, api, cls.label);
    const activeRecords = recordsFor(model, { api, className: cls.label }).filter((record) => availableForms.includes(record.form));
    let status;
    if (availableForms.length === 0) status = 'not implemented';
    else if (activeRecords.some((record) => record.status === 'conditional')) status = 'conditional';
    else if (activeRecords.some((record) => record.status === 'implemented')) status = 'implemented';
    else status = 'not applicable';
    let verification = 'not verified';
    if (availableForms.length > 0) {
      const values = new Set(activeRecords.map((record) => record.verification));
      verification = VERIFICATION_PRECEDENCE.find((value) => values.has(value)) ?? 'not verified';
    }
    const classKey = summaryRowKey(cls.label);
    const formsKey = availableForms.length === 0 ? 'none' : `${api}.${classKey}`;
    return {
      className: cls.label,
      classKey,
      label: t(`classes.${cls.label}.label`),
      detailUrl: model.urls.book(`${indexPath()}/${cls.page_slug}`),
      availableForms,
      formsKey,
      formsLabel: t(`summary.forms.${formsKey}`),
      status,
      verification,
    };
  });
}

export function summaryTableHeaders(t) {
  return [t('summary.table.device'), t('summary.table.available_forms'), t('summary.table.status'), t('summary.table.verification')];
}

export function summaryTableMd(model, api) {
  const t = model.t.en;
  const rows = summaryRows(model, api).map((row) => [
    `[${row.label}](${row.detailUrl})`,
    row.formsLabel,
    row.status,
    row.verification,
  ]);
  return mdTable(summaryTableHeaders(t), rows);
}

function summaryLinkVars(model) {
  return {
    book_link: model.urls.book(indexPath()),
    json_link: model.urls.json,
    cpu_blas_link: model.urls.book(`${indexPath()}/cpu-blas`),
  };
}

export function summaryApiIntro(model, api) {
  const t = model.t.en;
  return t('summary.api_intro', { ...summaryLinkVars(model), api });
}

export function summaryFacadeIntro(model) {
  const t = model.t.en;
  return t('summary.facade_intro', summaryLinkVars(model));
}

export function summaryLinks(model) {
  return model.t.en('summary.links', summaryLinkVars(model));
}

export function summaryApiNotes(model, api) {
  const t = model.t.en;
  const vars = summaryLinkVars(model);
  return [
    t(`summary.notes.faer.${api}`),
    t(`summary.notes.cpu.${api}`, vars),
    t('summary.notes.gpu'),
    t(`summary.notes.endpoint.${api}`),
  ];
}

export function summaryFacadeNotes(model) {
  const t = model.t.en;
  const vars = summaryLinkVars(model);
  return [
    t('summary.notes.faer.both'),
    t('summary.notes.cpu.both', vars),
    t('summary.notes.gpu'),
    t('summary.notes.endpoint.both'),
  ];
}

export function summaryFacadeHeadingMd(model, api) {
  return `[${api}](${model.urls.api(api)})`;
}
