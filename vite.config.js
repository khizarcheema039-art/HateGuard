import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, watch: { ignored: ['**/.venv/**', '**/node_modules/**', '**/dist/**', '**/model.safetensors', '**/tokenizer.json', '**/*.ipynb', '**/training_args.bin'] } },
  build: { rollupOptions: { output: { manualChunks(id) {
    const path = id.replaceAll('\\', '/');
    if (path.includes('/node_modules/recharts/')) return 'charts';
    if (path.includes('/node_modules/lucide-react/')) return 'icons';
    if (/\/node_modules\/(react|react-dom|react-router|react-router-dom|scheduler)\//.test(path)) return 'react-vendor';
  } } } },
});
