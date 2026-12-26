import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    // pages go through the server too, so the dev server cannot be used to skip the login
    proxy: Object.fromEntries(['/api', '/admin', '/login', '/design', '^/$'].map((p) => [p, 'http://localhost:4000'])),
  },
});
