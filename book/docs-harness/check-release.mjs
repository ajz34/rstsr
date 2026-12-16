#!/usr/bin/env node
// Post-publication verification for the docs projections.
//
// Run this only after the release tag has been pushed and docs.rs / the book
// site have been published. It is not part of PR CI and never runs during
// generation. It verifies:
//   - the release tag rstsr-v<version> is at HEAD and local generated outputs
//     are fresh with a valid capabilities.json checksum;
//   - each exact-version docs.rs crate root and device item page is published;
//   - the facade eigh/eigvalsh pages contain the generated # Device support
//     section (anchor, version, commit, links, class labels, verification);
//   - the facade rstsr::device_support page contains the summary-first tables,
//     notes, links, and no snapshot/commit/reviewed prose;
//   - the published book index and CPU BLAS pages contain the expected facts;
//   - the public capabilities.json is byte-identical to the local projection.
//
// Every target is pinned to the exact workspace version; /latest is never used.

import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import {
  buildModel,
  indexPath,
} from './render/ledger.mjs';
import { uniqueInOrder } from './render/common.mjs';
import { buildOutputs, CAPABILITIES_PATH } from './render/outputs.mjs';
import { verifyCapabilitiesText } from './render/capabilities.mjs';
import { latestLinkIssues, validateGeneratedOutputs, validateLedger } from './render/validate.mjs';
import { REPO_ROOT, docsRsUrl, getReleaseState } from './workspace-release.mjs';

const FIXED_CRATES = ['rstsr', 'rstsr-core', 'rstsr-linalg-traits'];
const API_FUNCTIONS = ['eigh', 'eigvalsh'];
const DEFAULT_TIMEOUT_MS = 30_000;
const DEFAULT_RETRIES = 2;
const DEFAULT_RETRY_DELAY_MS = 2_000;

function sleepDefault(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export function apiPageUrl(model, api) {
  const fn = api === 'eigh' ? 'eigh' : 'eigvalsh';
  return docsRsUrl('rstsr', model.version, `rstsr/prelude/linalg/fn.${fn}.html`);
}

export function bookUrl(model, ...segments) {
  return [model.urls.bookBase, ...segments.map((s) => String(s).replace(/^\/+|\/+$/g, ''))].filter(Boolean).join('/');
}

export function cratesForRelease(model) {
  return uniqueInOrder([...FIXED_CRATES, ...model.devices.map((d) => d.crate)]);
}

// Target registry. `tokens` are literal substrings expected in the response
// body; `exactTextPath` compares the body byte-for-byte with a local file.
export function releaseTargets(model, expectedCapabilitiesText = null) {
  const version = model.version;
  const commit = model.snap.source_commit;
  const manualCommits = model.evidence.filter((entry) => entry.type === 'manual').map((entry) => entry.commit);
  const targets = [];
  for (const crate of cratesForRelease(model)) {
    const root = crate.replaceAll('-', '_');
    targets.push({
      id: `crate:${crate}`,
      kind: 'crate-root',
      url: docsRsUrl(crate, version, `${root}/index.html`),
      expectExactVersion: true,
      tokens: [crate, root, version],
      requireStatusCode: 200,
    });
  }
  for (const device of model.devices) {
    targets.push({
      id: `device:${device.id}`,
      kind: 'device-item',
      url: model.urls.deviceDocs(device),
      expectExactVersion: true,
      tokens: [device.id, version],
      requireStatusCode: 200,
    });
  }
  const summaryForbiddenTokens = [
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
    'completeness',
    model.snap.date,
    model.snap.source_commit,
    ...manualCommits,
    '99 records',
    'a-Revomech',
    'MSI',
    '--test-threads=1',
  ];
  for (const api of API_FUNCTIONS) {
    const tokens = [
      'id="device-support"',
      `href="${model.urls.book(indexPath())}/serial"`,
      `href="${model.urls.book(indexPath())}/faer"`,
      `href="${model.urls.book(indexPath())}/cpu-blas"`,
      `href="${model.urls.book(indexPath())}/cuda"`,
      `href="${model.urls.book(indexPath())}/hip"`,
      'Available forms',
      model.urls.book(indexPath()),
      model.urls.json,
      'runtime-CI',
      'runtime-manual',
      'host-CI-only',
      'compile-only',
      'not applicable',
      'DeviceCudaPinned',
      'DeviceHipPinned',
      'KML',
      'Serial',
      'Faer',
      'CPU BLAS',
      'CUDA',
      'HIP',
    ];
    if (api === 'eigvalsh') tokens.push('eigvals_only', 'InvalidLayout', 'read-only/owned inputs', 'do not accept mutable views', 'caller-set eigvals_only');
    targets.push({
      id: `api:${api}`,
      kind: 'facade-api',
      url: apiPageUrl(model, api),
      expectExactVersion: true,
      tokens,
      forbiddenTokens: summaryForbiddenTokens,
      forbidCommitHashes: true,
      requireStatusCode: 200,
    });
  }
  targets.push({
    id: 'facade:device-support',
    kind: 'facade-page',
    url: docsRsUrl('rstsr', version, 'rstsr/device_support/index.html'),
    expectExactVersion: true,
    tokens: [
      'id="device-support"',
      'id="eigh"',
      'id="eigvalsh"',
      `href="${model.urls.book(indexPath())}"`,
      `href="${model.urls.book(indexPath())}/serial"`,
      `href="${model.urls.book(indexPath())}/faer"`,
      `href="${model.urls.book(indexPath())}/cpu-blas"`,
      `href="${model.urls.book(indexPath())}/cuda"`,
      `href="${model.urls.book(indexPath())}/hip"`,
      `href="${model.urls.json}"`,
      `href="${docsRsUrl('rstsr', version, 'rstsr/prelude/linalg/fn.eigh.html#device-support')}"`,
      `href="${docsRsUrl('rstsr', version, 'rstsr/prelude/linalg/fn.eigvalsh.html#device-support')}"`,
      'Available forms',
      'runtime-CI',
      'runtime-manual',
      'host-CI-only',
      'compile-only',
      'not applicable',
      'DeviceCudaPinned',
      'DeviceHipPinned',
      'Accelerate',
      'KML',
      'Serial',
      'Faer',
      'CPU BLAS',
      'CUDA',
      'HIP',
      'no successful builder solve',
      'caller-set eigvals_only',
    ],
    forbiddenTokens: summaryForbiddenTokens,
    forbidCommitHashes: true,
    requireStatusCode: 200,
  });
  targets.push({
    id: 'book:index',
    kind: 'book-index',
    url: bookUrl(model, indexPath()),
    expectBookBase: true,
    tokens: [
      'Device support',
      version,
      model.snap.date,
      commit,
      'DeviceCudaPinned',
      'DeviceCpuSerial',
      'reviewed: partial',
      'id="device-register"',
      'id="register-notes"',
      'id="transfer-endpoint"',
      'id="function-device-index"',
      'id="known-gaps"',
      'id="completeness"',
      `href="${new URL(model.urls.book(`${indexPath()}/cpu-blas`)).pathname}"`,
      `href="${new URL(model.urls.json).pathname}"`,
      'CPU BLAS',
      'capabilities.json',
      '99 records',
      'eigvalsh',
      'InvalidLayout',
      'DeviceAccelerate',
      'no successful builder solve',
      'caller-provided',
    ],
    forbiddenTokens: ['data-table=', 'data-backend='],
    requireStatusCode: 200,
  });
  targets.push({
    id: 'book:cpu-blas',
    kind: 'book-page',
    url: bookUrl(model, indexPath(), 'cpu-blas'),
    expectBookBase: true,
    tokens: [
      'CPU BLAS',
      version,
      model.snap.date,
      'DeviceOpenBLAS',
      'DeviceMKL',
      'DeviceKML',
      'id="backend-register"',
      'id="form-coverage"',
      'id="backend-status"',
      'id="backend-verification"',
      'id="backend-evidence"',
      'id="kml-exception"',
      'InvalidLayout',
      'eigvals_only',
      'runtime-CI',
      'compile-only',
      'DeviceAccelerate',
      'no successful builder solve',
      'caller must set',
      `href="${new URL(model.urls.json).pathname}"`,
    ],
    forbiddenTokens: ['data-table=', 'data-backend='],
    requireStatusCode: 200,
  });
  targets.push({
    id: 'json:capabilities',
    kind: 'capabilities-json',
    url: model.urls.json,
    expectSiteBase: true,
    exactText: expectedCapabilitiesText,
    requireStatusCode: 200,
  });
  return targets;
}

export function normalizeText(text) {
  return typeof text === 'string' ? text : '';
}

export function validateResponseForTarget(target, response, model) {
  const issues = [];
  const status = response.status ?? 0;
  const body = normalizeText(response.text);
  const finalUrl = response.url ?? target.url;
  if (target.requireStatusCode && status !== target.requireStatusCode) {
    if (status === 404) issues.push(`${target.id}: not published (HTTP 404) at ${finalUrl}`);
    else issues.push(`${target.id}: expected HTTP ${target.requireStatusCode}, got ${status} at ${finalUrl}`);
    return issues;
  }
  if (target.expectExactVersion) {
    if (!finalUrl.startsWith('https://docs.rs/')) {
      issues.push(`${target.id}: response did not come from docs.rs: ${finalUrl}`);
    } else if (!finalUrl.includes(`/${model.version}/`)) {
      issues.push(`${target.id}: docs.rs response is not pinned to exact version ${model.version}: ${finalUrl}`);
    }
  }
  if (target.expectBookBase) {
    if (!finalUrl.startsWith(model.urls.bookBase)) {
      issues.push(`${target.id}: response did not come from the book site ${model.urls.bookBase}: ${finalUrl}`);
    }
  }
  if (target.expectSiteBase) {
    if (!finalUrl.startsWith(model.urls.siteBase)) {
      issues.push(`${target.id}: response did not come from the site ${model.urls.siteBase}: ${finalUrl}`);
    }
  }
  issues.push(...latestLinkIssues(target.id, finalUrl).issues);
  if (target.exactText !== null && target.exactText !== undefined) {
    if (body !== target.exactText) {
      const max = Math.max(body.length, target.exactText.length);
      let at = -1;
      for (let i = 0; i < max; i += 1) {
        if (body[i] !== target.exactText[i]) {
          at = i;
          break;
        }
      }
      issues.push(
        `${target.id}: published capabilities.json differs from local expected text (${body.length} vs ${target.exactText.length} bytes, first difference at byte ${at}); re-run npm run docs:generate and republish`,
      );
      issues.push(...verifyCapabilitiesText(body).issues.map((issue) => `${target.id}: ${issue}`));
    }
  }
  for (const token of target.tokens ?? []) {
    if (!body.includes(token)) issues.push(`${target.id}: published page is missing expected token ${JSON.stringify(token)}`);
  }
  for (const token of target.forbiddenTokens ?? []) {
    if (body.includes(token)) issues.push(`${target.id}: published page contains forbidden legacy token ${JSON.stringify(token)}`);
  }
  if (target.forbidCommitHashes) {
    const hashes = [...new Set(body.match(/\b[0-9a-f]{40}\b/g) ?? [])];
    if (hashes.length) issues.push(`${target.id}: published summary must not carry commit hashes (${hashes.join(', ')})`);
  }
  if (!target.tokens?.length && !target.exactText && body.length === 0) {
    issues.push(`${target.id}: published page is empty`);
  }
  return issues;
}

function shouldRetryStatus(status) {
  return status === 429 || (status >= 500 && status <= 599);
}

export async function fetchText(fetchImpl, url, { timeoutMs = DEFAULT_TIMEOUT_MS, retries = DEFAULT_RETRIES, retryDelayMs = DEFAULT_RETRY_DELAY_MS, sleepImpl = sleepDefault } = {}) {
  let attempt = 0;
  let lastError = null;
  let lastResponse = null;
  while (attempt <= retries) {
    attempt += 1;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const response = await fetchImpl(url, {
        redirect: 'follow',
        signal: controller.signal,
        headers: { accept: 'text/html,application/json;q=0.9,*/*;q=0.8' },
      });
      const status = response.status ?? (response.ok ? 200 : 0);
      const text = await response.text();
      const result = {
        status,
        ok: response.ok ?? (status >= 200 && status < 300),
        url: response.url || url,
        text,
      };
      lastResponse = result;
      if (!shouldRetryStatus(status) || attempt > retries) return result;
      await sleepImpl(retryDelayMs);
    } catch (error) {
      lastError = error;
      if (attempt > retries) break;
      await sleepImpl(retryDelayMs);
    } finally {
      clearTimeout(timer);
    }
  }
  if (lastResponse) return lastResponse;
  throw new Error(lastError ? lastError.message : `fetch failed for ${url}`);
}

export function localReleaseChecks({ rootDir = REPO_ROOT, model = buildModel(), requireReleaseTag = true } = {}) {
  const issues = [];
  if (requireReleaseTag) {
    const state = getReleaseState({ rootDir, version: model.version });
    if (!state.isReleaseTag) {
      issues.push(
        `release state: tag ${state.tag} is not at HEAD (${state.reason}); docs:release verifies published release artifacts and requires the release tag to point at HEAD`,
      );
    }
  }
  issues.push(...validateLedger(model));
  const { files, issues: outputIssues } = buildOutputs(model);
  issues.push(...outputIssues, ...validateGeneratedOutputs(model, files));
  for (const [rel, { content }] of files) {
    const abs = path.join(rootDir, rel);
    if (!fs.existsSync(abs)) {
      issues.push(`local generated output missing: ${rel}`);
      continue;
    }
    if (fs.readFileSync(abs, 'utf8') !== content) issues.push(`local generated output is stale: ${rel}`);
  }
  const capabilitiesContent = files.get(CAPABILITIES_PATH)?.content ?? '';
  const verified = verifyCapabilitiesText(capabilitiesContent);
  if (verified.issues.length) issues.push(...verified.issues.map((issue) => `local capabilities.json: ${issue}`));
  return { issues, model, files, expectedCapabilitiesText: capabilitiesContent };
}

export async function checkRelease({
  rootDir = REPO_ROOT,
  model = buildModel(),
  fetchImpl = globalThis.fetch,
  local = true,
  requireReleaseTag = true,
  timeoutMs = DEFAULT_TIMEOUT_MS,
  retries = DEFAULT_RETRIES,
  retryDelayMs = DEFAULT_RETRY_DELAY_MS,
  sleepImpl = sleepDefault,
  log = () => {},
} = {}) {
  const issues = [];
  let expectedCapabilitiesText = null;
  if (local) {
    const localResult = localReleaseChecks({ rootDir, model, requireReleaseTag });
    issues.push(...localResult.issues);
    expectedCapabilitiesText = localResult.expectedCapabilitiesText;
  } else {
    const verified = verifyCapabilitiesText(fs.readFileSync(path.join(rootDir, CAPABILITIES_PATH), 'utf8'));
    expectedCapabilitiesText = fs.readFileSync(path.join(rootDir, CAPABILITIES_PATH), 'utf8');
    if (verified.issues.length) issues.push(...verified.issues.map((issue) => `local capabilities.json: ${issue}`));
  }
  if (issues.length) {
    return { issues, targetsChecked: 0, targets: releaseTargets(model, expectedCapabilitiesText) };
  }
  if (typeof fetchImpl !== 'function') throw new Error('checkRelease requires a fetch implementation');
  const targets = releaseTargets(model, expectedCapabilitiesText);
  const results = [];
  for (const target of targets) {
    let response = null;
    let fetchError = null;
    try {
      response = await fetchText(fetchImpl, target.url, { timeoutMs, retries, retryDelayMs, sleepImpl });
    } catch (error) {
      fetchError = error;
    }
    let targetIssues;
    if (fetchError) {
      targetIssues = [`${target.id}: GET ${target.url} failed: ${fetchError.message}`];
    } else {
      targetIssues = validateResponseForTarget(target, response, model);
      if (targetIssues.length && response.status !== 404) {
        targetIssues.push(`${target.id}: checked URL ${response.url ?? target.url}`);
      }
    }
    results.push({ target, response, issues: targetIssues });
    issues.push(...targetIssues);
    log(`${targetIssues.length ? 'FAIL' : 'ok  '} ${target.id} ${target.url}`);
  }
  return { issues, targetsChecked: targets.length, targets, results };
}

function parseArgs(argv) {
  const options = { timeoutMs: DEFAULT_TIMEOUT_MS, retries: DEFAULT_RETRIES, retryDelayMs: DEFAULT_RETRY_DELAY_MS };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--help' || arg === '-h') return { help: true };
    if (arg === '--timeout-ms') options.timeoutMs = Number(argv[++i]);
    else if (arg === '--retries') options.retries = Number(argv[++i]);
    else if (arg === '--retry-delay-ms') options.retryDelayMs = Number(argv[++i]);
    else throw new Error(`unknown argument ${JSON.stringify(arg)}`);
  }
  for (const key of ['timeoutMs', 'retries', 'retryDelayMs']) {
    if (!Number.isFinite(options[key]) || options[key] < 0) throw new Error(`${key} must be a non-negative number`);
  }
  return options;
}

async function main() {
  let options;
  try {
    options = parseArgs(process.argv.slice(2));
  } catch (error) {
    console.error(error.message);
    process.exit(2);
  }
  if (options.help) {
    console.log(`Usage: node docs-harness/check-release.mjs [--timeout-ms N] [--retries N] [--retry-delay-ms N]

Post-publication verification. Run after the rstsr-v<version> release tag is
pushed and docs.rs plus the book site are published. Verifies the local release
state and generated freshness, then fetches every exact-version docs.rs crate
root, device item page, facade eigh/eigvalsh page, book index and CPU BLAS pages,
and the public capabilities.json. Fails on any missing/unpublished target; never
falls back to /latest.
`);
    return;
  }
  const model = buildModel();
  console.log(`docs:release checks published artifacts for RSTSR ${model.version} (tag rstsr-v${model.version})`);
  let result;
  try {
    result = await checkRelease({
      rootDir: REPO_ROOT,
      model,
      fetchImpl: globalThis.fetch,
      timeoutMs: options.timeoutMs,
      retries: options.retries,
      retryDelayMs: options.retryDelayMs,
      log: (line) => console.log(line),
    });
  } catch (error) {
    console.error(`docs:release failed: ${error.message}`);
    process.exit(1);
  }
  if (result.issues.length) {
    console.error(`docs:release failed with ${result.issues.length} issue(s):`);
    for (const issue of result.issues) console.error(`- ${issue}`);
    process.exit(1);
  }
  console.log(`docs:release passed: ${result.targetsChecked} published target(s) match the local snapshot.`);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  await main();
}
