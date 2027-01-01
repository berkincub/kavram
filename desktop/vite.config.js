import { copyFileSync, mkdirSync } from "node:fs";
import { resolve } from "node:path";
import { defineConfig } from "vite";

const publicIfcDir = resolve(import.meta.dirname, "public/web-ifc");
const wasmFile = resolve(import.meta.dirname, "node_modules/web-ifc/web-ifc.wasm");
mkdirSync(publicIfcDir, { recursive: true });
copyFileSync(wasmFile, resolve(publicIfcDir, "web-ifc.wasm"));

export default defineConfig({
  base: "./",
  clearScreen: false,
  server: { strictPort: true, port: 1420 },
  build: { outDir: "dist", emptyOutDir: true },
});
