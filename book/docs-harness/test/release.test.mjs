import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { buildModel, indexPath } from '../render/ledger.mjs';
import { buildOutputs, CAPABILITIES_PATH } from '../render/outputs.mjs';
import {
  apiPageUrl,
  bookUrl,
  checkRelease,
  cratesForRelease,
  fetchText,
  localReleaseChecks,
  normalizeText,
  releaseTargets,
  validateResponseForTarget,
} from '../check-release.mjs';
import { releaseTagName } from '../workspace-release.mjs';
import { commitAll, git, initGitRepo, tempDir, writeFiles } from './helpers.mjs';

const model = buildModel();
const { files: built } = buildOutputs(model);
const capsText = built.get(CAPABILITIES_PATH).content;
const targets = releaseTargets(model, capsText);

const goodBody = (target) => {
  if (target.exactText) return target.exactText;
  return `${target.tokens.join('\n')}\n`;
};
const responseFor = (target, overrides = {}) => ({
  status: 200,
  ok: true,
  url: target.url,
  text: goodBody(target),
  ...overrides,
});
const fetchResponseFor = (target, overrides = {}) => {
  const response = responseFor(target, overrides);
  return { ...response, text: async () => response.text };
};

test('release target registry pins exact versions and summary-first tokens', () => {
  const crates = cratesForRelease(model);
  assert.equal(crates.length, 11);
  assert.deepEqual(crates.slice(0, 3), ['rstsr', 'rstsr-core', 'rstsr-linalg-traits']);
  assert.equal(new Set(targets.map((t) => t.id)).size, targets.length, 'target ids unique');
  assert.equal(targets.length, 28);
  for (const target of targets) {
    assert.equal(target.url.includes('/latest'), false, `${target.id}: never use /latest`);
    if (target.expectExactVersion) {
      assert.ok(target.url.includes(`/${model.version}/`), `${target.id}: exact version URL ${target.url}`);
      assert.equal(target.url.includes('/latest'), false);
    }
    if (target.kind === 'crate-root' || target.kind === 'device-item' || target.kind === 'facade-api' || target.kind === 'facade-page') {
      assert.equal(target.requireStatusCode, 200);
      assert.ok(target.tokens.length > 0);
    }
  }
  assert.equal(new Set(targets.filter((t) => t.kind === 'device-item').map((t) => t.id)).size, 11);
  for (const api of ['eigh', 'eigvalsh']) {
    const target = targets.find((t) => t.id === `api:${api}`);
    assert.equal(target.url, `https://docs.rs/rstsr/${model.version}/rstsr/prelude/linalg/fn.${api}.html`);
    for (const anchor of ['serial', 'faer', 'cpu-blas', 'cuda', 'hip']) {
      assert.ok(target.tokens.includes(`href="${model.urls.book(indexPath())}/${anchor}"`), `${api}: class detail link ${anchor}`);
      assert.equal(target.tokens.includes(`id="${anchor}"`), false, `${api}: summary must not have per-class heading anchors`);
    }
    for (const token of ['id="device-support"', 'Available forms', 'DeviceCudaPinned', 'DeviceHipPinned', 'host-CI-only', 'not applicable', 'runtime-CI', 'runtime-manual']) {
      assert.ok(target.tokens.includes(token), `${api}: summary token ${token}`);
    }
    for (const forbidden of [model.version, model.snap.date, model.snap.source_commit, 'reviewed: partial', 'Snapshot:']) {
      assert.equal(target.tokens.includes(forbidden), false, `${api}: summary must not require provenance boilerplate ${forbidden}`);
    }
    if (api === 'eigvalsh') {
      assert.ok(target.tokens.includes('InvalidLayout'));
      assert.ok(target.tokens.includes('eigvals_only'));
      assert.ok(target.tokens.includes('caller-set eigvals_only'));
      assert.ok(target.tokens.includes('read-only/owned inputs'));
      assert.ok(target.tokens.includes('do not accept mutable views'));
    } else {
      assert.equal(target.tokens.includes('InvalidLayout'), false);
      assert.equal(target.tokens.includes('eigvals_only'), false);
      assert.equal(target.tokens.includes('caller-set eigvals_only'), false);
      assert.equal(target.tokens.includes('read-only/owned inputs'), false);
      assert.equal(target.tokens.includes('do not accept mutable views'), false);
    }
    for (const token of ['Device class', 'Form key', '| Route |', '**Legend.**', '**Status legend**', '**Route legend**', '**Verification legend**', '**Evidence and review**', '**Conditions:**', '**Evidence:**', 'Evidence register', '99 records', 'a-Revomech', 'MSI', '--test-threads=1', 'Snapshot:', 'snapshot date', 'source commit', 'reviewed: partial', 'completeness', model.snap.date, model.snap.source_commit, ...model.evidence.filter((entry) => entry.type === 'manual').map((entry) => entry.commit)]) {
      assert.ok(target.forbiddenTokens.includes(token), `${api}: forbidden legacy token ${token}`);
    }
    assert.equal(target.forbidCommitHashes, true, `${api}: must reject 40-hex commit hashes`);
    assert.ok(!target.tokens.includes('Device class'));
  }
  const indexTarget = targets.find((t) => t.id === 'book:index');
  assert.equal(indexTarget.url, bookUrl(model, 'reference/device-support'));
  assert.ok(indexTarget.url.startsWith(model.urls.bookBase));
  for (const anchor of ['device-register', 'register-notes', 'transfer-endpoint', 'function-device-index', 'known-gaps', 'completeness']) {
    assert.ok(indexTarget.tokens.includes(`id="${anchor}"`), `index token ${anchor}`);
  }
  assert.ok(indexTarget.tokens.includes('href="/rstsr/data/capabilities.json"'));
  for (const token of ['DeviceAccelerate', 'no successful builder solve', 'caller-provided']) {
    assert.ok(indexTarget.tokens.includes(token), `index token ${token}`);
  }
  assert.ok(indexTarget.forbiddenTokens.includes('data-table='));
  const cpuTarget = targets.find((t) => t.id === 'book:cpu-blas');
  assert.equal(cpuTarget.url, bookUrl(model, 'reference/device-support', 'cpu-blas'));
  for (const anchor of ['backend-register', 'form-coverage', 'backend-status', 'backend-verification', 'backend-evidence', 'kml-exception']) {
    assert.ok(cpuTarget.tokens.includes(`id="${anchor}"`), `cpu token ${anchor}`);
  }
  assert.ok(cpuTarget.forbiddenTokens.includes('data-backend='));
  for (const token of ['DeviceAccelerate', 'no successful builder solve', 'caller must set']) {
    assert.ok(cpuTarget.tokens.includes(token), `cpu token ${token}`);
  }
  const jsonTarget = targets.find((t) => t.id === 'json:capabilities');
  assert.equal(jsonTarget.url, 'https://restgroup.github.io/rstsr/data/capabilities.json');
  assert.equal(jsonTarget.exactText, capsText);
  assert.equal(targets.filter((t) => t.kind === 'facade-api').every((t) => t.url === apiPageUrl(model, t.id.split(':')[1])), true);
  const facadeTarget = targets.find((t) => t.id === 'facade:device-support');
  assert.equal(facadeTarget.url, `https://docs.rs/rstsr/${model.version}/rstsr/device_support/index.html`);
  for (const token of ['id="device-support"', 'id="eigh"', 'id="eigvalsh"', 'Available forms', 'DeviceCudaPinned', 'no successful builder solve', 'caller-set eigvals_only']) {
    assert.ok(facadeTarget.tokens.includes(token), `facade token ${token}`);
  }
  assert.equal(facadeTarget.forbidCommitHashes, true);
  assert.ok(facadeTarget.forbiddenTokens.includes('Snapshot:'));
  assert.ok(facadeTarget.forbiddenTokens.includes(model.evidence.find((entry) => entry.type === 'manual').commit));
});

test('response validation reports missing tokens, exact-version/base mismatches, legacy markup, and JSON drift', () => {
  for (const target of targets) {
    assert.deepEqual(validateResponseForTarget(target, responseFor(target), model), [], `${target.id} good response`);
  }
  const api = targets.find((t) => t.id === 'api:eigh');
  assert.deepEqual(
    validateResponseForTarget(api, responseFor(api, { status: 404, ok: false, text: 'not found' }), model).some((i) => /not published \(HTTP 404\)/.test(i) && i.includes('api:eigh')),
    true,
  );
  assert.ok(
    validateResponseForTarget(api, responseFor(api, { text: goodBody(api).replace('DeviceCudaPinned', 'DeviceUnknown') }), model).some((i) => /missing expected token "DeviceCudaPinned"/.test(i)),
  );
  assert.ok(
    validateResponseForTarget(api, responseFor(api, { text: `${goodBody(api)}\n<th>Device class</th>` }), model).some((i) => /forbidden legacy token "Device class"/.test(i)),
  );
  assert.ok(
    validateResponseForTarget(api, responseFor(api, { text: `${goodBody(api)}\nSnapshot: RSTSR ${model.version} (snapshot date, source commit ${model.snap.source_commit}); reviewed: partial; completeness: all.\n` }), model).some((i) => /forbidden legacy token "Snapshot:"/.test(i)),
  );
  const manual = model.evidence.find((entry) => entry.type === 'manual');
  assert.ok(
    validateResponseForTarget(api, responseFor(api, { text: `${goodBody(api)}\nManual commit ${manual.commit}\n` }), model).some((i) => /forbidden legacy token|commit hashes/.test(i)),
  );
  assert.ok(
    validateResponseForTarget(api, responseFor(api, { text: `${goodBody(api)}\n${'a'.repeat(40)}\n` }), model).some((i) => /commit hashes/.test(i)),
  );
  assert.ok(
    validateResponseForTarget(api, responseFor(api, { url: `https://docs.rs/rstsr/latest/rstsr/prelude/linalg/fn.eigh.html` }), model).some((i) => /not pinned to exact version|latest/.test(i)),
  );
  // Non-exact-version API URL: explicit check with a fake version URL.
  const wrongVersion = { ...api, url: `https://docs.rs/rstsr/9.9.9/rstsr/prelude/linalg/fn.eigh.html` };
  const wrongVersionIssues = validateResponseForTarget(wrongVersion, responseFor(api, { url: wrongVersion.url }), model);
  assert.ok(wrongVersionIssues.some((i) => /not pinned to exact version/.test(i)));
  const index = targets.find((t) => t.id === 'book:index');
  assert.ok(
    validateResponseForTarget(index, responseFor(index, { url: 'https://example.invalid/docs/reference/device-support' }), model).some((i) => /did not come from the book site/.test(i)),
  );
  assert.ok(
    validateResponseForTarget(index, responseFor(index, { text: `${goodBody(index)}\n<table data-table="device-register">` }), model).some((i) => /forbidden legacy token "data-table="/.test(i)),
  );
  assert.ok(
    validateResponseForTarget(index, responseFor(index, { text: goodBody(index).replace('id="known-gaps"', '') }), model).some((i) => /missing expected token "id=\\"known-gaps\\""/.test(i)),
  );
  const json = targets.find((t) => t.id === 'json:capabilities');
  assert.ok(
    validateResponseForTarget(json, responseFor(json, { text: `${capsText} ` }), model).some((i) => /differs from local expected text/.test(i)),
  );
  const tampered = capsText.replace('"implemented": 56', '"implemented": 55');
  assert.ok(
    validateResponseForTarget(json, responseFor(json, { text: tampered }), model).some((i) => /differs from local expected text/.test(i)),
  );
  assert.equal(normalizeText(undefined), '');
  assert.equal(normalizeText('x'), 'x');
});

test('fetchText retries transient failures and returns permanent statuses immediately', async () => {
  const sleeps = [];
  let calls = 0;
  const okResponse = () => ({ status: 200, ok: true, url: 'https://example.test/x', text: async () => 'ok' });
  const result = await fetchText(
    async () => {
      calls += 1;
      return calls === 1 ? { status: 503, ok: false, url: 'https://example.test/x', text: async () => 'busy' } : okResponse();
    },
    'https://example.test/x',
    { retries: 2, retryDelayMs: 7, sleepImpl: async (ms) => sleeps.push(ms) },
  );
  assert.equal(calls, 2);
  assert.equal(result.status, 200);
  assert.deepEqual(sleeps, [7]);

  let calls404 = 0;
  const notFound = await fetchText(
    async () => {
      calls404 += 1;
      return { status: 404, ok: false, url: 'https://example.test/missing', text: async () => 'nope' };
    },
    'https://example.test/missing',
    { retries: 3, sleepImpl: async () => assert.fail('404 must not sleep/retry') },
  );
  assert.equal(calls404, 1);
  assert.equal(notFound.status, 404);

  let calls429 = 0;
  const limited = await fetchText(
    async () => {
      calls429 += 1;
      return { status: 429, ok: false, url: 'https://example.test/rl', text: async () => 'slow' };
    },
    'https://example.test/rl',
    { retries: 1, retryDelayMs: 0, sleepImpl: async () => {} },
  );
  assert.equal(calls429, 2);
  assert.equal(limited.status, 429);

  let callsThrow = 0;
  const recovered = await fetchText(
    async () => {
      callsThrow += 1;
      if (callsThrow === 1) throw new Error('socket reset');
      return okResponse();
    },
    'https://example.test/x',
    { retries: 1, retryDelayMs: 0, sleepImpl: async () => {} },
  );
  assert.equal(recovered.status, 200);
  assert.equal(callsThrow, 2);

  await assert.rejects(
    () => fetchText(async () => { throw new Error('network down'); }, 'https://example.test/x', { retries: 1, retryDelayMs: 0, sleepImpl: async () => {} }),
    /network down/,
  );
});

test('checkRelease verifies all mock targets, retries transient errors, and names failures', async () => {
  const root = tempDir('rstsr-release-');
  writeFiles(root, [[CAPABILITIES_PATH, capsText]]);
  const goodFetch = async (url) => {
    const target = targets.find((t) => t.url === url);
    assert.ok(target, `unexpected fetch URL ${url}`);
    return fetchResponseFor(target);
  };
  const result = await checkRelease({
    rootDir: root,
    model,
    fetchImpl: goodFetch,
    local: false,
    retryDelayMs: 0,
    sleepImpl: async () => {},
  });
  assert.deepEqual(result.issues, []);
  assert.equal(result.targetsChecked, 28);
  assert.equal(result.results.length, 28);

  // One transient 500 on the API target is retried.
  const api = targets.find((t) => t.id === 'api:eigvalsh');
  let apiCalls = 0;
  const flakyFetch = async (url) => {
    if (url === api.url) {
      apiCalls += 1;
      if (apiCalls === 1) return { status: 500, ok: false, url, text: async () => 'oops' };
    }
    return goodFetch(url);
  };
  const retried = await checkRelease({ rootDir: root, model, fetchImpl: flakyFetch, local: false, retryDelayMs: 0, sleepImpl: async () => {} });
  assert.deepEqual(retried.issues, []);
  assert.equal(apiCalls, 2);

  // A 404 is reported with the target name and not retried.
  const cpu = targets.find((t) => t.id === 'book:cpu-blas');
  const missing404 = await checkRelease({
    rootDir: root,
    model,
    fetchImpl: async (url) => (url === cpu.url ? { status: 404, ok: false, url, text: async () => 'missing' } : goodFetch(url)),
    local: false,
    retryDelayMs: 0,
    sleepImpl: async () => {},
  });
  assert.ok(missing404.issues.some((i) => i.includes('book:cpu-blas') && /not published/.test(i)));
  assert.equal(missing404.targetsChecked, 28);

  // Missing tokens, forbidden legacy markup, and stale JSON are each reported.
  const badFetch = async (url) => {
    const target = targets.find((t) => t.url === url);
    if (target.id === 'api:eigh') return fetchResponseFor(target, { text: `${goodBody(target)}\n<th>Device class</th>` });
    if (target.id === 'book:index') return fetchResponseFor(target, { text: goodBody(target).replace('id="completeness"', '') });
    if (target.kind === 'capabilities-json') return fetchResponseFor(target, { text: `${capsText}\n` });
    return fetchResponseFor(target);
  };
  const broken = await checkRelease({ rootDir: root, model, fetchImpl: badFetch, local: false, retryDelayMs: 0, sleepImpl: async () => {} });
  assert.ok(broken.issues.some((i) => i.includes('api:eigh') && /Device class/.test(i)));
  assert.ok(broken.issues.some((i) => i.includes('book:index') && /completeness/.test(i)));
  assert.ok(broken.issues.some((i) => i.includes('json:capabilities') && /differs from local expected text/.test(i)));

  // Local capabilities tampering stops before any fetch.
  const badRoot = tempDir('rstsr-release-bad-');
  writeFiles(badRoot, [[CAPABILITIES_PATH, `${capsText} `]]);
  let fetched = false;
  const localBad = await checkRelease({
    rootDir: badRoot,
    model,
    fetchImpl: async () => { fetched = true; throw new Error('should not fetch'); },
    local: false,
    retryDelayMs: 0,
    sleepImpl: async () => {},
  });
  assert.equal(fetched, false);
  assert.equal(localBad.targetsChecked, 0);
  assert.ok(localBad.issues.some((i) => /capabilities\.json|checksum|formatting/.test(i)));
  fs.rmSync(root, { recursive: true, force: true });
  fs.rmSync(badRoot, { recursive: true, force: true });
});

test('localReleaseChecks requires the release tag at HEAD and fresh outputs', () => {
  const root = tempDir('rstsr-release-local-');
  initGitRepo(root);
  writeFiles(root, [['placeholder.txt', 'x\n']]);
  commitAll(root, 'initial');
  for (const [rel, entry] of built) {
    writeFiles(root, [[rel, entry.content]]);
  }
  // Make outputs part of the tagged commit so the tree is clean and covered.
  const head = commitAll(root, 'generated outputs');
  git(root, ['tag', releaseTagName(model.version), head]);
  const good = localReleaseChecks({ rootDir: root, model, requireReleaseTag: true });
  assert.deepEqual(good.issues, []);
  assert.equal(good.expectedCapabilitiesText, capsText);

  // Without the release tag the check fails, unless tag gating is disabled.
  git(root, ['tag', '-d', releaseTagName(model.version)]);
  const missingTag = localReleaseChecks({ rootDir: root, model, requireReleaseTag: true });
  assert.ok(missingTag.issues.some((i) => /release state: tag .* is not at HEAD/.test(i)));
  assert.deepEqual(localReleaseChecks({ rootDir: root, model, requireReleaseTag: false }).issues, []);

  // A tag on an older commit is not accepted.
  git(root, ['tag', releaseTagName(model.version), 'HEAD^']);
  const oldTag = localReleaseChecks({ rootDir: root, model, requireReleaseTag: true });
  assert.ok(oldTag.issues.some((i) => /release state: tag .* is not at HEAD/.test(i)));

  // Stale or missing generated output is reported.
  git(root, ['tag', '-d', releaseTagName(model.version)]);
  git(root, ['tag', releaseTagName(model.version)]);
  fs.appendFileSync(path.join(root, 'book/docs/reference/device-support/index.mdx'), '\nstale\n');
  fs.appendFileSync(path.join(root, 'rstsr/src/docs/device_support.md'), '\nstale\n');
  const stale = localReleaseChecks({ rootDir: root, model, requireReleaseTag: true });
  assert.ok(stale.issues.some((i) => i.includes('book/docs/reference/device-support/index.mdx') && /stale|local generated output/.test(i)));
  assert.ok(stale.issues.some((i) => i.includes('rstsr/src/docs/device_support.md') && /stale|local generated output|hand-edited/.test(i)));
  fs.rmSync(root, { recursive: true, force: true });
});
