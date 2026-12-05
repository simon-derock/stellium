import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// In development the live Round 2 agent (./serve.sh) runs on :8710 and the Round 1 API on :8000.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    proxy: {
      "/api/r2": "http://127.0.0.1:8710",
      "/api": "http://127.0.0.1:8000",
      "/health": "http://127.0.0.1:8000",
    },
  },
  // Two pages: the console, and the Round 2 write-up with its paper colours from the first paint.
  build: {
    outDir: "dist",
    sourcemap: false,
    rollupOptions: {
      input: {
        index: "index.html",
        round2: "round2.html",
      },
    },
  },
});
