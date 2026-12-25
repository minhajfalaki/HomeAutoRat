import { defineConfig } from 'vite';

// base './' = relative paths, so the build works from any GitHub Pages sub-path with no server code.
export default defineConfig({
  base: './',
  optimizeDeps: { exclude: ['@mujoco/mujoco'] },
  build: { target: 'es2022', chunkSizeWarningLimit: 4000, rollupOptions: { input: { main: 'index.html', walk: 'walk.html' } } },
});
