// Cloudflare Workers Static Assets configuration for `cf deploy ./dist`
// Target account is resolved from CLOUDFLARE_ACCOUNT_ID (never hardcoded in VCS).
export default {
  worker: {
    name: 'gpu-boats',
    compatibilityDate: '2026-12-16',
    domains: ['gpu.boats'],
    workersDev: false,
    assets: {
      htmlHandling: 'force-trailing-slash',
      notFoundHandling: '404-page',
    },
  },
};
