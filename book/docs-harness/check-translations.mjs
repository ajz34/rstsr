#!/usr/bin/env node
// Checks that every changed English user-facing page has a correspondingly
// changed zh-hans translation (and vice versa for existence).
//
//   node docs-harness/check-translations.mjs --base <commit-ish>
//
// English is the source of truth: a page added or changed under book/docs or
// book/dev (including canonical ADRs consumed through symlinks) must land with
// its mapped zh-hans page in the same change. zh-hans-only edits remain valid.

import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { REPO_ROOT } from './workspace-release.mjs';

const EN_USER_ROOT = 'book/docs';
const ZH_USER_ROOT = 'book/i18n/zh-hans/docusaurus-plugin-content-docs/current';
const EN_DEV_ROOT = 'book/dev';
const ZH_DEV_ROOT = 'book/i18n/zh-hans/docusaurus-plugin-content-docs-dev/current';
const CANONICAL_ADR_ROOT = 'rstsr-agents/adr';

function toPosix(p) {
  return p.split(path.sep).join('/');
}

// Map an English user-facing page or canonical ADR to its zh-hans counterpart.
export function mapEnToZh(rel) {
  const p = toPosix(rel);
  if (p.startsWith(`${EN_USER_ROOT}/`)) {
    const rest = p.slice(`${EN_USER_ROOT}/`.length);
    if (!/\.mdx?$/.test(rest)) return null;
    return `${ZH_USER_ROOT}/${rest}`;
  }
  if (p.startsWith(`${EN_DEV_ROOT}/`)) {
    const rest = p.slice(`${EN_DEV_ROOT}/`.length);
    if (!/\.mdx?$/.test(rest)) return null;
    return `${ZH_DEV_ROOT}/${rest.replace(/\.md$/, '.mdx')}`;
  }
  if (p.startsWith(`${CANONICAL_ADR_ROOT}/`)) {
    const rest = p.slice(`${CANONICAL_ADR_ROOT}/`.length);
    if (!/\.mdx?$/.test(rest)) return null;
    return `${ZH_DEV_ROOT}/adr/${rest.replace(/\.md$/, '.mdx')}`;
  }
  return null;
}

export function isEnglishUserPage(rel) {
  const p = toPosix(rel);
  return mapEnToZh(p) !== null;
}

function runGit(rootDir, args, { allowFailure = false } = {}) {
  try {
    return execFileSync('git', ['-C', rootDir, ...args], {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'pipe'],
    }).trimEnd();
  } catch (error) {
    if (allowFailure) return null;
    throw new Error(`git ${args.join(' ')} failed: ${error.message}`);
  }
}

export function listChangedPaths({ rootDir, base }) {
  const resolved = runGit(rootDir, ['rev-parse', '--verify', '--quiet', `${base}^{commit}`], { allowFailure: true });
  if (!resolved) throw new Error(`base revision ${JSON.stringify(base)} is not a commit in ${rootDir}`);
  const mergeBase = runGit(rootDir, ['merge-base', resolved, 'HEAD'], { allowFailure: true }) ?? resolved;
  const tracked = (runGit(rootDir, ['diff', '--name-only', '--no-renames', mergeBase, '--']) ?? '')
    .split(/\r?\n/)
    .filter(Boolean);
  const untracked = (runGit(rootDir, ['ls-files', '--others', '--exclude-standard']) ?? '')
    .split(/\r?\n/)
    .filter(Boolean);
  return [...new Set([...tracked, ...untracked])].map(toPosix).sort();
}

export function checkTranslations({ rootDir, base, exists = (rel) => fsExists(rootDir, rel), changedPaths }) {
  const issues = [];
  const changes = changedPaths ?? listChangedPaths({ rootDir, base });
  const changedSet = new Set(changes);
  const enChanged = changes.filter((p) => mapEnToZh(p) !== null);
  const checked = [];
  for (const en of enChanged) {
    const zh = mapEnToZh(en);
    checked.push({ en, zh });
    const enExists = exists(en);
    const zhExists = exists(zh);
    if (enExists) {
      if (!zhExists) {
        issues.push(`${en}: changed English page is missing its zh-hans counterpart ${zh}`);
      } else if (!changedSet.has(zh)) {
        issues.push(`${en}: changed English page requires ${zh} to be updated in the same change`);
      }
    } else {
      // English page removed: the translation must be removed too.
      if (zhExists) issues.push(`${en}: English page was removed but ${zh} still exists`);
      else if (!changedSet.has(zh)) issues.push(`${en}: English page was removed; ${zh} must be removed in the same change`);
    }
  }
  // Report zh-hans pages that exist without an English source page.
  for (const changed of changes) {
    if (changed.startsWith(`${ZH_USER_ROOT}/`) || changed.startsWith(`${ZH_DEV_ROOT}/`)) {
      if (!exists(changed)) continue;
      // Reverse mapping is intentionally not exhaustive for generated dev pages;
      // report only obvious user-doc orphans here.
      if (changed.startsWith(`${ZH_USER_ROOT}/`)) {
        const en = `${EN_USER_ROOT}/${changed.slice(`${ZH_USER_ROOT}/`.length).replace(/\.mdx$/, '.mdx')}`;
        if (!exists(en) && !changedSet.has(en) && !exists(en.replace(/\.mdx$/, '.md'))) {
          issues.push(`${changed}: zh-hans page has no English source ${en}`);
        }
      }
    }
  }
  return { issues, checked, changedCount: changes.length };
}

function fsExists(rootDir, rel) {
  try {
    return fs.existsSync(path.join(rootDir, rel));
  } catch {
    return false;
  }
}

function parseArgs(argv) {
  let base = null;
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--help' || arg === '-h') return { help: true };
    if (arg === '--base') {
      base = argv[i + 1];
      i += 1;
      if (!base) throw new Error('--base requires a commit-ish argument');
    } else if (arg.startsWith('--base=')) {
      base = arg.slice('--base='.length);
      if (!base) throw new Error('--base requires a commit-ish argument');
    } else {
      throw new Error(`unknown argument ${JSON.stringify(arg)}`);
    }
  }
  if (!base) throw new Error('--base <commit-ish> is required');
  return { base };
}

async function main() {
  let args;
  try {
    args = parseArgs(process.argv.slice(2));
  } catch (error) {
    console.error(error.message);
    process.exit(2);
  }
  if (args.help) {
    console.log(`Usage: node docs-harness/check-translations.mjs --base <commit-ish>

Checks that changed English user-facing pages (book/docs, book/dev, and
canonical rstsr-agents/adr) have updated zh-hans counterparts in the same
change. --base is required; in CI it is the PR base SHA or HEAD^ on main.
`);
    return;
  }
  const rootDir = REPO_ROOT;
  let result;
  try {
    result = checkTranslations({ rootDir, base: args.base });
  } catch (error) {
    console.error(`docs:translations failed: ${error.message}`);
    process.exit(1);
  }
  if (result.issues.length) {
    console.error(`docs:translations failed with ${result.issues.length} issue(s):`);
    for (const issue of result.issues) console.error(`- ${issue}`);
    process.exit(1);
  }
  console.log(`docs:translations passed: ${result.checked.length} changed English page(s) checked across ${result.changedCount} changed path(s).`);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  await main();
}
