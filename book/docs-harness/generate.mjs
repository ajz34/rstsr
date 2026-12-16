#!/usr/bin/env node
// Regenerates the checked-in capability-ledger projections, or validates them.
//
//   node docs-harness/generate.mjs             generate all projections
//   node docs-harness/generate.mjs --check     validate ledger + metadata + wiring + freshness
//   node docs-harness/generate.mjs --validate  validate ledger + metadata + wiring (no freshness)
//
// Generation is offline and deterministic. Metadata freshness is enforced by
// --check (npm run docs:check), not by default generation, so ledger/rendering
// work can proceed while user-page metadata is being curated.

import fs from 'node:fs';
import path from 'node:path';
import { buildModel } from './render/ledger.mjs';
import { buildOutputs } from './render/outputs.mjs';
import {
  scanImplementors,
  validateAllOffline,
  validateBookMetadata,
  validateGeneratedOutputs,
  validateLedger,
  validateWiring,
} from './render/validate.mjs';
import { REPO_ROOT } from './workspace-release.mjs';

function parseArgs(argv) {
  const flags = new Set(argv);
  for (const arg of flags) {
    if (!['--check', '--validate', '--help', '-h'].includes(arg)) {
      throw new Error(`unknown argument ${JSON.stringify(arg)}`);
    }
  }
  return {
    check: flags.has('--check'),
    validate: flags.has('--validate'),
    help: flags.has('--help') || flags.has('-h'),
  };
}

function printIssues(issues) {
  for (const issue of issues) console.error(`- ${issue}`);
}

function writeOutputs(files) {
  let written = 0;
  for (const [rel, { content }] of files) {
    const abs = path.join(REPO_ROOT, rel);
    fs.mkdirSync(path.dirname(abs), { recursive: true });
    fs.writeFileSync(abs, content);
    written += 1;
  }
  return written;
}

function main() {
  let args;
  try {
    args = parseArgs(process.argv.slice(2));
  } catch (error) {
    console.error(error.message);
    process.exit(2);
  }
  if (args.help) {
    console.log(`Usage: node docs-harness/generate.mjs [--check|--validate]

  (no flags)   Validate the ledger and generate all checked-in projections.
  --check      Validate ledger, user-page metadata, wiring, generated output
               semantics, and freshness without writing anything.
  --validate   Validate ledger, user-page metadata, and wiring without writing
               or comparing generated files.
`);
    return;
  }
  if (args.check && args.validate) {
    console.error('--check and --validate are mutually exclusive');
    process.exit(2);
  }

  const model = buildModel();
  if (args.check) {
    const { files, issues: outputIssues } = buildOutputs(model);
    const issues = [...outputIssues, ...validateAllOffline({ model, files, includeFreshness: true })];
    if (issues.length) {
      console.error(`docs:check failed with ${issues.length} issue(s):`);
      printIssues(issues);
      process.exit(1);
    }
    console.log(`docs:check passed: ledger, metadata (${model.version}), wiring, and ${files.size} generated outputs are consistent and fresh.`);
    return;
  }
  if (args.validate) {
    const issues = [
      ...validateLedger(model),
      ...scanImplementors(model).issues,
      ...validateBookMetadata({ rootDir: model.rootDir, version: model.version }).issues,
      ...validateWiring({ rootDir: model.rootDir, version: model.version }),
    ];
    if (issues.length) {
      console.error(`docs:validate failed with ${issues.length} issue(s):`);
      printIssues(issues);
      process.exit(1);
    }
    console.log(`docs:validate passed: ledger, metadata (${model.version}), and repository wiring are consistent.`);
    return;
  }

  const ledgerIssues = [...validateLedger(model), ...scanImplementors(model).issues];
  if (ledgerIssues.length) {
    console.error(`generation refused: ledger/source validation failed with ${ledgerIssues.length} issue(s):`);
    printIssues(ledgerIssues);
    process.exit(1);
  }
  const { files, issues: outputIssues } = buildOutputs(model);
  const outputValidation = [...outputIssues, ...validateGeneratedOutputs(model, files)];
  if (outputValidation.length) {
    console.error(`generation refused: generated output validation failed with ${outputValidation.length} issue(s):`);
    printIssues(outputValidation);
    process.exit(1);
  }
  const written = writeOutputs(files);
  console.log(`docs:generate wrote ${written} generated projections for RSTSR ${model.version} (snapshot ${model.snap.date}, commit ${model.snap.source_commit.slice(0, 8)}).`);
}

main();
