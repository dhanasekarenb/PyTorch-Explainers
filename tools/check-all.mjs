// Runs every check script under src/explainers and reports pass or fail. Needs only Node. Run: npm run check
// A check is a file named check.mjs or <name>.check.mjs. Other .mjs files are helpers that the checks import.
import { spawn } from 'node:child_process';
import { readdirSync } from 'node:fs';
import { join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const AT_ONCE = 4;
// SqueezeNet's check starts one process for each of its photos, so it runs by itself at the end.
const ALONE = ['src/explainers/models/squeezenet/check.mjs'];

const checks = readdirSync(join(root, 'src/explainers'), { recursive: true, withFileTypes: true })
  .filter((f) => f.isFile() && /(^|\.)check\.mjs$/.test(f.name))
  .map((f) => relative(root, join(f.parentPath, f.name)).replaceAll('\\', '/'))
  .sort();

let passed = 0;
const failed = [];

const run = (file) =>
  new Promise((done) => {
    const child = spawn(process.execPath, [join(root, file)], { cwd: root });
    let out = '';
    child.stdout.on('data', (d) => (out += d));
    child.stderr.on('data', (d) => (out += d));
    child.on('close', (code) => {
      // A check that prints nothing did not run its sums, so it does not count as a pass.
      const ok = code === 0 && out.trim() !== '';
      console.log(`${ok ? 'pass' : 'FAIL'}  ${file}`);
      if (ok) passed++;
      else {
        failed.push(file);
        console.log(out.trim() ? out.trim().split('\n').slice(-20).join('\n') : `No output, exit code ${code}.`);
      }
      done();
    });
  });

const queue = checks.filter((f) => !ALONE.includes(f));
await Promise.all(
  Array.from({ length: AT_ONCE }, async () => {
    while (queue.length) await run(queue.shift());
  }),
);
for (const file of checks.filter((f) => ALONE.includes(f))) await run(file);

console.log(`\n${checks.length} checks: ${passed} passed, ${failed.length} failed.`);
for (const file of failed) console.log(`  failed: ${file}`);
process.exit(failed.length || !checks.length ? 1 : 0);
