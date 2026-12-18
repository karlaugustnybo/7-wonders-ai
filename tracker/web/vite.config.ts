import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The engine runs in the local Python API (py7wonders_ml.tracker_api);
// the dev server forwards /api to it so the app needs no CORS.
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, strictPort: true, proxy: { "/api": "http://127.0.0.1:8765" } },
});
