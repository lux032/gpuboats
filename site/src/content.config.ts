import { defineCollection, z } from 'astro:content';
import { glob } from 'astro/loaders';

const docs = defineCollection({
  loader: glob({ pattern: '**/*.md', base: './src/content/docs' }),
  schema: z.object({
    title: z.string(),
    description: z.string(),
    lang: z.enum(['en', 'zh']),
    slugKey: z.string(), // '' for index, 'installation', etc.
    chapter: z.string().optional(),
    updated: z.string().optional(),
  }),
});

export const collections = { docs };
