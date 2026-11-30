import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Participant app at /, monitor dashboard at /dashboard (same bundle, chosen by location.pathname).
// /ws and /api are proxied to the backend on 127.0.0.1:8000.
export default defineConfig({
  plugins: [react()],
  server: {
    host: '0.0.0.0',
    port: 5173,
    strictPort: true,
    proxy: {
      '/ws': { target: 'ws://127.0.0.1:8000', ws: true, changeOrigin: true },
      '/api': { target: 'http://127.0.0.1:8000', changeOrigin: true },
    },
  },
})
