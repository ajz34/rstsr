// Renders the summary-first `# Device support` block embedded in the linalg
// API Markdown. One compact five-row table states caller-facing availability,
// status and verification per public device class; at most four short notes
// cover important exceptions and link the form-level book detail pages and
// machine JSON. Routes, per-form conditions and evidence stay in those detail
// views.

import { mdList } from './common.mjs';
import {
  summaryApiIntro,
  summaryApiNotes,
  summaryTableMd,
} from './summary.mjs';

export function renderApiBlock(model, api) {
  const t = model.t.en;
  return [
    `# ${t('api.heading')}`,
    summaryApiIntro(model, api),
    summaryTableMd(model, api),
    mdList(summaryApiNotes(model, api)),
  ].join('\n\n');
}
