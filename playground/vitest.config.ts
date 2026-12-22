import { defineConfig } from "vitest/config";

// Unit tests run offline in plain Node: they import app code by relative path and never
// start Nuxt, so no Nuxt test environment is needed.
export default defineConfig({
  test: {
    environment: "node",
    include: ["tests/**/*.test.ts"],
  },
});
