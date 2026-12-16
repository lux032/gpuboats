// Cloudflare Workers Static Assets configuration for `cf deploy ./dist`
// Target account is resolved from CLOUDFLARE_ACCOUNT_ID (never hardcoded in VCS).
// When the gpu.boats zone is added to Cloudflare, uncomment `domains: ['gpu.boats']`.
export default {
  worker: {
    name: 'gpu-boats',
    compatibilityDate: '2026-12-16',
    workersDev: true,
    assets: {
      htmlHandling: 'force-trailing-slash',
      notFoundHandling: '404-page',
    },
  },
};
