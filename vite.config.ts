import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

export default defineConfig(({ isSsrBuild }) => ({
  plugins: [react()],
  // The second build only makes the script that writes the HTML pages. It needs no copy of the data.
  build: { copyPublicDir: !isSsrBuild },
  server: {
    port: 5200,
    strictPort: true,
  },
}));
