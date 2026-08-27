/** Runs every algorithm test file in its own node process; exits non-zero on any failure. */
import { execFileSync } from 'node:child_process'
import { readdirSync } from 'node:fs'
import { join, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'

const dir = dirname(fileURLToPath(import.meta.url))
const files = readdirSync(dir).filter(f => f.endsWith('.test.ts')).sort()
let failed = 0
for (const f of files) {
  console.log(`\n=== ${f}`)
  try {
    execFileSync('node', ['--experimental-strip-types', '--no-warnings', join(dir, f)], { stdio: 'inherit' })
  } catch {
    failed++
  }
}
console.log(failed === 0 ? `\nAll ${files.length} test suites passed.` : `\n${failed}/${files.length} suites FAILED.`)
process.exit(failed === 0 ? 0 : 1)
