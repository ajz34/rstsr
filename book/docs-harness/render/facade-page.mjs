// Renders the feature-independent `rstsr::device_support` page included by
// rustdoc. Markdown only: no feature-gated intra-doc links, no JSX. The page
// is a summary projection over the same table rows as the API blocks; details
// stay in the linked book pages and machine JSON.

import { mdList } from './common.mjs';
import {
  summaryFacadeHeadingMd,
  summaryFacadeIntro,
  summaryFacadeNotes,
  summaryLinks,
  summaryTableMd,
} from './summary.mjs';

const FACADE_APIS = ['eigh', 'eigvalsh'];

export function renderFacadePage(model) {
  const t = model.t.en;
  const parts = [`# ${t('api.heading')}`, summaryFacadeIntro(model)];
  for (const api of FACADE_APIS) {
    parts.push(`## ${summaryFacadeHeadingMd(model, api)}`, summaryTableMd(model, api));
  }
  parts.push(mdList(summaryFacadeNotes(model)), summaryLinks(model));
  return `${parts.join('\n\n')}\n`;
}
