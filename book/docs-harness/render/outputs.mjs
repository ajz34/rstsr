// Computes every checked-in projection of the capability ledger. Reading the
// authored API Markdown is intentional: generation only replaces the marked
// generated region and the exact-version order-semantics link, leaving
// authored prose untouched.

import fs from 'node:fs';
import path from 'node:path';
import { renderApiBlock } from './api-block.mjs';
import { generatedBookFiles } from './book-pages.mjs';
import { buildCapabilities } from './capabilities.mjs';
import { renderFacadePage } from './facade-page.mjs';
import { API_ORDER } from './ledger.mjs';

export const BEGIN_MARKER = '<!-- BEGIN GENERATED: device-support -->';
export const END_MARKER = '<!-- END GENERATED: device-support -->';

export const API_DOC_PATHS = {
  eigh: 'rstsr-linalg-traits/src/docs/eigh.md',
  eigvalsh: 'rstsr-linalg-traits/src/docs/eigvalsh.md',
};

export const FACADE_DOC_PATH = 'rstsr/src/docs/device_support.md';
export const CAPABILITIES_PATH = 'book/static/data/capabilities.json';

function countOccurrences(text, needle) {
  let count = 0;
  let index = 0;
  while ((index = text.indexOf(needle, index)) !== -1) {
    count += 1;
    index += needle.length;
  }
  return count;
}

export function syncOrderSemanticsLink(content, expectedUrl) {
  const pattern = /https:\/\/docs\.rs\/rstsr\/[^/\s)"']+\/rstsr\/order_semantics\/index\.html/g;
  const matches = content.match(pattern) ?? [];
  return {
    content: content.replace(pattern, expectedUrl),
    count: matches.length,
    stale: matches.some((url) => url !== expectedUrl),
  };
}

export function updateApiDocFile(model, api, content) {
  const issues = [];
  const beginCount = countOccurrences(content, BEGIN_MARKER);
  const endCount = countOccurrences(content, END_MARKER);
  if (beginCount !== 1 || endCount !== 1) {
    issues.push(
      `${API_DOC_PATHS[api]}: expected exactly one generated block marker pair, found ${beginCount} begin and ${endCount} end marker(s)`,
    );
    return { content, issues };
  }
  const beginIndex = content.indexOf(BEGIN_MARKER);
  const endIndex = content.indexOf(END_MARKER);
  if (endIndex < beginIndex) {
    issues.push(`${API_DOC_PATHS[api]}: generated block end marker appears before begin marker`);
    return { content, issues };
  }
  const block = renderApiBlock(model, api);
  const before = content.slice(0, beginIndex + BEGIN_MARKER.length);
  const after = content.slice(endIndex);
  let updated = `${before}\n${block}\n${after}`;
  const expectedOrderLink = model.urls.orderSemantics();
  const synced = syncOrderSemanticsLink(updated, expectedOrderLink);
  if (synced.count === 0) {
    issues.push(`${API_DOC_PATHS[api]}: no exact-version order_semantics link found to synchronize`);
  }
  updated = synced.content;
  return { content: updated, issues };
}

export function buildOutputs(model) {
  const files = new Map();
  const issues = [];

  for (const api of API_ORDER) {
    const filePath = path.join(model.rootDir, API_DOC_PATHS[api]);
    const current = fs.readFileSync(filePath, 'utf8');
    const updated = updateApiDocFile(model, api, current);
    issues.push(...updated.issues);
    files.set(API_DOC_PATHS[api], { content: updated.content, kind: 'api-block' });
  }

  files.set(FACADE_DOC_PATH, { content: renderFacadePage(model), kind: 'facade-page' });

  for (const [filePath, entry] of generatedBookFiles(model)) {
    files.set(filePath, { content: entry.content, kind: 'book-page' });
  }

  const capabilities = buildCapabilities(model);
  files.set(CAPABILITIES_PATH, { content: capabilities.text, kind: 'machine-json' });

  return { files, issues, capabilities };
}
