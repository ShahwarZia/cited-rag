// https://nuxt.com/docs/api/configuration/nuxt-config
export default defineNuxtConfig({
  modules: ["@nuxt/ui"],
  css: ["~/assets/css/main.css"],
  // A browser-only client of an external API: pdfjs, pointer capture and `window` need no SSR.
  ssr: false,
  runtimeConfig: {
    public: {
      // Overridden at runtime by NUXT_PUBLIC_API_BASE.
      apiBase: "http://127.0.0.1:8000",
    },
  },
  typescript: {
    // Type-check the Vitest unit tests with the app code they import (`nuxt typecheck`
    // otherwise only covers tests/nuxt/).
    tsConfig: { include: ["../tests/**/*"] },
  },
  compatibilityDate: "2026-12-21",
});
