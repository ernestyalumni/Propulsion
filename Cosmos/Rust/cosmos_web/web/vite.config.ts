import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

// Relative asset paths, so dist/ works from any directory or host.
export default defineConfig({
  base: "./",
  build: {
    target: "es2022",
    assetsInlineLimit: 0,
    chunkSizeWarningLimit: 1200,
    rolldownOptions: {
      input: {
        main: fileURLToPath(new URL("./index.html", import.meta.url)),
        coldGas: fileURLToPath(new URL("./cold-gas.html", import.meta.url)),
      },
    },
  },
});
