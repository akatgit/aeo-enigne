import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      // FastAPI app (api/main.py) — run with: uvicorn api.main:app --port 8000
      '/api': 'http://localhost:8000',
    },
  },
})
