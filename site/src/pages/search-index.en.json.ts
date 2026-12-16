import { getCollection } from 'astro:content';
import type { APIRoute } from 'astro';
import { docUrl } from '../data/docsNav';
import { CATEGORY_META } from '../data/i18n';
import { SITE_MODELS } from '../data/models';

export const GET: APIRoute = async () => {
  const docs = await getCollection('docs', (e) => e.data.lang === 'en');
  const docItems = docs.map((d) => ({
    type: 'doc',
    title: d.data.title,
    subtitle: d.data.description,
    url: docUrl('en', d.data.slugKey),
    keywords: `${d.data.title} ${d.data.description} ${(d.body || '').slice(0, 1400)}`,
    badge: d.data.chapter ? `Doc ${d.data.chapter}` : 'Docs',
  }));

  const modelItems = SITE_MODELS.map((m) => ({
    type: 'model',
    title: m.shortName,
    subtitle: `${m.paramsLabel} · ${m.descEn}`,
    url: `/models/?model=${encodeURIComponent(m.id)}#calculator`,
    keywords: `${m.id} ${m.vendor} ${m.shortName} ${m.preferredGpu} ${CATEGORY_META[m.category].en} ${m.template}`,
    badge: m.preferredGpu,
  }));

  return new Response(JSON.stringify([...docItems, ...modelItems]), {
    headers: { 'Content-Type': 'application/json; charset=utf-8' },
  });
};
