#!/usr/bin/env node
/**
 * Tier 1 Headless Physics & Motion Diagnostic CLI
 *
 * Uses Vite's built-in SSR module loader to execute TypeScript simulation modules
 * directly in Node (zero WebGL, zero extra dependencies) and outputs PNG space-time /
 * skeleton / streakline sheets + report.json.
 *
 * Usage:
 *   npm run diag
 *   npm run diag -- --scenario=waves
 *   npm run diag -- --scenario=yacht --out=./tmp-diag
 */

import { createServer } from 'vite';
import { resolve } from 'node:path';

function parseArgs(argv) {
  let filter = '';
  let outDir = resolve(process.cwd(), 'diagnostics-out');
  for (const arg of argv) {
    if (arg.startsWith('--scenario=')) {
      filter = arg.slice('--scenario='.length);
    } else if (arg.startsWith('--out=')) {
      outDir = resolve(process.cwd(), arg.slice('--out='.length));
    }
  }
  return { filter, outDir };
}

async function main() {
  const { filter, outDir } = parseArgs(process.argv.slice(2));
  const server = await createServer({
    server: { middlewareMode: true, hmr: false },
    appType: 'custom',
    logLevel: 'error',
    optimizeDeps: { noDiscovery: true },
  });

  try {
    const mod = await server.ssrLoadModule('/scripts/diagnostics/headlessSuite.ts');
    const report = mod.runDiagnosticSuite({ outDir, filter });

    console.log(`\nBaltic Sea Sim — Motion & Space-Time Diagnostics (${outDir})\n`);
    for (const s of report.scenarios) {
      const badge = s.passed ? 'PASS' : 'WARN';
      console.log(`[${badge}] ${s.id.padEnd(16)} -> ${s.imageFile} (${s.metrics.elapsedMs}ms)`);
      console.log(`       metrics:   ${JSON.stringify(s.metrics)}`);
      const anomKeys = Object.keys(s.anomalies).filter((k) => s.anomalies[k] > 0);
      if (anomKeys.length > 0) {
        console.log(`       anomalies: ${anomKeys.map((k) => `${k}=${s.anomalies[k]}`).join(', ')}`);
      }
    }
    console.log(`\nReport JSON: ${resolve(outDir, 'report.json')}`);
    console.log(`Overall: ${report.allPassed ? 'ALL PASSED' : 'ANOMALIES DETECTED'}\n`);
  } finally {
    await server.close();
  }
}

main().catch((err) => {
  console.error('Diagnostic run failed:', err);
  process.exit(1);
});
