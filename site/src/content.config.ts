import { defineCollection, z } from 'astro:content';
import { glob } from 'astro/loaders';

const daily = defineCollection({
  loader: glob({ pattern: ['**/*.md', '!**/*_template.md'], base: '../daily' }),
  schema: z.object({
    date: z.coerce.date(),
    week: z.string().optional(),
    track: z.string().default('misc'),
    secondaryTracks: z.array(z.string()).default([]),
    type: z.enum(['study', 'paper', 'project', 'review', 'note']).default('study'),
    topic: z.string(),
    summary: z.string().optional(),
    tags: z.array(z.string()).default([]),
    duration: z.number().optional(),
    hasCards: z.boolean().optional(),
    status: z.enum(['draft', 'generated', 'published']).default('draft'),
  }),
});

const topicDocSchema = z
  .object({
    title: z.string().optional(),
    summary: z.string().optional(),
    category: z.string().optional(),
    date: z.coerce.date().optional(),
    tags: z.array(z.string()).default([]),
  })
  .passthrough();

const hsiDocs = defineCollection({
  loader: glob({
    pattern: ['README.md', 'papers/*.md', 'experiments/*.md', '!**/*_template.md'],
    base: '../hsi_msi_fusion',
  }),
  schema: topicDocSchema,
});

const agentDocs = defineCollection({
  loader: glob({
    pattern: ['README.md', 'notes/*.md', 'projects/*.md', 'evals/*.md', '!**/*_template.md'],
    base: '../ai_agent',
  }),
  schema: topicDocSchema,
});

const topicDocs = defineCollection({
  loader: glob({
    pattern: ['**/*.md', '!**/*_template.md'],
    base: '../topics',
  }),
  schema: topicDocSchema,
});

const planDocs = defineCollection({
  loader: glob({
    pattern: ['PLAN.md', 'REVIEW_POOL.md'],
    base: '../plan',
  }),
  schema: z.object({}).passthrough(),
});

export const collections = { daily, hsiDocs, agentDocs, topicDocs, planDocs };
