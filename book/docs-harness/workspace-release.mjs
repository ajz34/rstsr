// Workspace release identity shared by the docs harness and docusaurus.config.js.
// Synchronous by design: Docusaurus loads its config synchronously.

import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
export const HARNESS_DIR = here;
export const BOOK_DIR = path.resolve(here, '..');
export const REPO_ROOT = path.resolve(here, '..', '..');

const SEMVER = /^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$/;

export function readWorkspaceVersion(rootDir = REPO_ROOT) {
  const manifestPath = path.join(rootDir, 'Cargo.toml');
  const text = fs.readFileSync(manifestPath, 'utf8');
  const lines = text.split(/\r?\n/);
  const start = lines.findIndex((line) => /^\[workspace\.package\]\s*$/.test(line));
  if (start === -1) {
    throw new Error(`[workspace.package] not found in ${manifestPath}`);
  }
  let version = null;
  for (let index = start + 1; index < lines.length; index += 1) {
    const line = lines[index];
    if (/^\s*\[/.test(line)) break;
    const match = line.match(/^\s*version\s*=\s*"([^"]+)"\s*$/);
    if (match) {
      version = match[1];
      break;
    }
  }
  if (!version) {
    throw new Error(`workspace.package.version not found in ${manifestPath}`);
  }
  if (!SEMVER.test(version)) {
    throw new Error(`workspace version ${JSON.stringify(version)} is not a supported version string`);
  }
  return version;
}

export function publicSeries(version) {
  const match = version.match(/^(\d+)\.(\d+)\./);
  if (!match) throw new Error(`cannot derive public series from version ${JSON.stringify(version)}`);
  return `${match[1]}.${match[2]}`;
}

export function releaseTagName(version) {
  return `rstsr-v${version}`;
}

function runGit(rootDir, args) {
  return execFileSync('git', ['-C', rootDir, ...args], {
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
  }).trim();
}

// A release is current only when HEAD is exactly the commit the release tag
// points at. A missing git checkout is treated as a development state, never
// silently as a release.
export function getReleaseState({ rootDir = REPO_ROOT, version = readWorkspaceVersion(rootDir) } = {}) {
  const tag = releaseTagName(version);
  const base = {
    version,
    series: publicSeries(version),
    tag,
    head: null,
    tagCommit: null,
    tagsAtHead: [],
    isReleaseTag: false,
    reason: null,
  };
  let head;
  try {
    head = runGit(rootDir, ['rev-parse', '--verify', 'HEAD']);
  } catch {
    return { ...base, reason: 'not-a-git-checkout' };
  }
  let tagCommit = null;
  try {
    tagCommit = runGit(rootDir, ['rev-parse', '--verify', '--quiet', `refs/tags/${tag}^{commit}`]);
  } catch {
    tagCommit = null;
  }
  let tagsAtHead = [];
  try {
    const out = runGit(rootDir, ['tag', '--points-at', 'HEAD']);
    tagsAtHead = out ? out.split(/\r?\n/).filter(Boolean) : [];
  } catch {
    tagsAtHead = [];
  }
  if (tagCommit === null) {
    return { ...base, head, tagsAtHead, reason: 'release-tag-absent' };
  }
  if (tagCommit !== head) {
    return { ...base, head, tagCommit, tagsAtHead, reason: 'release-tag-not-at-head' };
  }
  if (!tagsAtHead.includes(tag)) {
    return { ...base, head, tagCommit, tagsAtHead, reason: 'release-tag-not-listed-at-head' };
  }
  return { ...base, head, tagCommit, tagsAtHead, isReleaseTag: true, reason: 'release-tag-at-head' };
}

export function docsRsUrl(crate, version, subpath = '') {
  const clean = String(subpath).replace(/^\/+/, '');
  return `https://docs.rs/${crate}/${version}/${clean}`;
}
