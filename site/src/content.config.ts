import { defineCollection, z } from 'astro:content';
import { glob } from 'astro/loaders';

const daily = defineCollection({
  loader: glob({ pattern: '**/*.md', base: '../daily' }),
  schema: z.object({
    date: z.coerce.date(),
    week: z.string().default('Week 1'),
    track: z.enum(['HSI-MSI', 'Agent', 'Review']).default('HSI-MSI'),
    topic: z.string(),
    summary: z.string().optional(),
    tags: z.array(z.string()).default([]),
    status: z.enum(['draft', 'generated', 'published']).default('draft'),
  }),
});

const hsiDocs = defineCollection({
  loader: glob({
    pattern: ['README.md', 'papers/*.md', 'experiments/*.md'],
    base: '../hsi_msi_fusion',
  }),
  schema: z.object({
    title: z.string().optional(),
    date: z.coerce.date().optional(),
    tags: z.array(z.string()).default([]),
  }).passthrough(),
});

const agentDocs = defineCollection({
  loader: glob({
    pattern: ['README.md', 'notes/*.md'],
    base: '../ai_agent',
  }),
  schema: z.object({
    title: z.string().optional(),
    date: z.coerce.date().optional(),
    tags: z.array(z.string()).default([]),
  }).passthrough(),
});

const planDocs = defineCollection({
  loader: glob({
    pattern: ['PLAN.md', 'REVIEW_POOL.md'],
    base: '../plan',
  }),
  schema: z.object({}).passthrough(),
});

export const collections = { daily, hsiDocs, agentDocs, planDocs };
