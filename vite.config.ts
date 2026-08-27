import { defineConfig } from 'vite'
import type { Plugin } from 'vite'
import { viteSingleFile } from 'vite-plugin-singlefile'
import { writeFileSync } from 'node:fs'
import { resolve } from 'node:path'

/** Dev-only helper: lets the page save a recorded agent trajectory to disk. */
const saveEndpoint = (): Plugin => ({
  name: 'meshforge-save-endpoint',
  configureServer(server) {
    server.middlewares.use('/__save-trajectory', (req, res) => {
      if (req.method !== 'POST') { res.statusCode = 405; res.end(); return }
      const chunks: Buffer[] = []
      req.on('data', c => chunks.push(c))
      req.on('end', () => {
        writeFileSync(resolve(__dirname, 'scratch-trajectory.json'), Buffer.concat(chunks))
        res.end('saved')
      })
    })
  },
})

export default defineConfig(({ mode }) => ({
  plugins: mode === 'single' ? [viteSingleFile()] : [saveEndpoint()],
  build: {
    outDir: mode === 'single' ? 'dist-single' : 'dist',
    target: 'es2022',
    assetsInlineLimit: mode === 'single' ? 100000000 : 4096,
  },
  server: { port: 5199, strictPort: true },
}))
