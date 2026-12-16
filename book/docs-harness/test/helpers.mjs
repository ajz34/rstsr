// Shared test helpers: model/output fixtures, a small JSON Schema subset
// validator, and temp git repository utilities. No network access.

import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

export function resolveType(value) {
  if (value === null) return 'null';
  if (Array.isArray(value)) return 'array';
  if (Number.isInteger(value)) return 'integer';
  return typeof value;
}

function resolvePointer(root, pointer) {
  if (pointer === '#') return root;
  if (!pointer.startsWith('#/')) throw new Error(`unsupported $ref ${pointer}`);
  let node = root;
  for (const part of pointer.slice(2).split('/')) {
    const key = part.replaceAll('~1', '/').replaceAll('~0', '~');
    node = node?.[key];
    if (node === undefined) throw new Error(`unresolved $ref ${pointer}`);
  }
  return node;
}

// Validates the JSON Schema keywords used by docs-harness/schema.json. This
// avoids depending on a transitive npm package while still exercising the
// checked-in schema.
export function validateSchema(schema, value, root = schema, pointer = '#') {
  const issues = [];
  const check = (node, current, at) => {
    if (node === true || node === undefined) return;
    if (node === false) {
      issues.push(`${at}: schema forbids any value`);
      return;
    }
    if (node.$ref) {
      check(resolvePointer(root, node.$ref), current, at);
    }
    if (node.allOf) for (const sub of node.allOf) check(sub, current, at);
    if (node.if) {
      const branchIssues = validateSchema(node.if, current, root, at);
      if (node.if && branchIssues.length === 0 && node.then) check(node.then, current, at);
    }
    if (node.type) {
      const types = Array.isArray(node.type) ? node.type : [node.type];
      const actual = resolveType(current);
      const ok = types.some((type) => {
        if (type === 'number') return typeof current === 'number' && Number.isFinite(current);
        if (type === 'integer') return Number.isInteger(current);
        return actual === type;
      });
      if (!ok) {
        issues.push(`${at}: expected type ${types.join('|')}, got ${actual}`);
        return;
      }
    }
    if (node.const !== undefined && JSON.stringify(current) !== JSON.stringify(node.const)) {
      issues.push(`${at}: expected const ${JSON.stringify(node.const)}, got ${JSON.stringify(current)}`);
    }
    if (node.enum && !node.enum.some((item) => JSON.stringify(item) === JSON.stringify(current))) {
      issues.push(`${at}: value ${JSON.stringify(current)} is not in enum ${JSON.stringify(node.enum)}`);
    }
    if (typeof current === 'string') {
      if (node.minLength !== undefined && current.length < node.minLength) issues.push(`${at}: string shorter than ${node.minLength}`);
      if (node.pattern !== undefined && !new RegExp(node.pattern).test(current)) issues.push(`${at}: string does not match ${node.pattern}`);
    }
    if (typeof current === 'number' && node.minimum !== undefined && current < node.minimum) {
      issues.push(`${at}: number below minimum ${node.minimum}`);
    }
    if (Array.isArray(current)) {
      if (node.minItems !== undefined && current.length < node.minItems) issues.push(`${at}: array shorter than ${node.minItems}`);
      if (node.items) current.forEach((item, index) => check(node.items, item, `${at}[${index}]`));
    }
    if (current && typeof current === 'object' && !Array.isArray(current)) {
      for (const key of node.required ?? []) {
        if (!(key in current)) issues.push(`${at}: missing required property ${key}`);
      }
      for (const [key, sub] of Object.entries(node.properties ?? {})) {
        if (key in current) check(sub, current[key], `${at}.${key}`);
      }
      if (node.additionalProperties === false) {
        for (const key of Object.keys(current)) {
          if (!(key in (node.properties ?? {}))) issues.push(`${at}: unexpected property ${key}`);
        }
      } else if (node.additionalProperties && typeof node.additionalProperties === 'object') {
        for (const [key, val] of Object.entries(current)) {
          if (!(key in (node.properties ?? {}))) check(node.additionalProperties, val, `${at}.${key}`);
        }
      }
    }
  };
  check(schema, value, pointer);
  return issues;
}

export function tempDir(prefix = 'rstsr-docs-test-') {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

export function writeFiles(rootDir, files) {
  for (const [rel, content] of files) {
    const abs = path.join(rootDir, rel);
    fs.mkdirSync(path.dirname(abs), { recursive: true });
    fs.writeFileSync(abs, content);
  }
}

export function git(rootDir, args) {
  return execFileSync('git', ['-C', rootDir, ...args], {
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
    env: {
      ...process.env,
      GIT_AUTHOR_NAME: 'Docs Harness Test',
      GIT_AUTHOR_EMAIL: 'docs-harness@example.invalid',
      GIT_COMMITTER_NAME: 'Docs Harness Test',
      GIT_COMMITTER_EMAIL: 'docs-harness@example.invalid',
    },
  }).trim();
}

export function initGitRepo(rootDir) {
  git(rootDir, ['init', '-q', '-b', 'main']);
  git(rootDir, ['config', 'user.name', 'Docs Harness Test']);
  git(rootDir, ['config', 'user.email', 'docs-harness@example.invalid']);
}

export function commitAll(rootDir, message) {
  git(rootDir, ['add', '-A']);
  git(rootDir, ['commit', '-q', '-m', message]);
  return git(rootDir, ['rev-parse', 'HEAD']);
}

export function harnessUrl(rel = 'render/ledger.mjs') {
  return pathToFileURL(path.resolve(import.meta.dirname, '..', rel)).href;
}
