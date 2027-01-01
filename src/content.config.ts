import { defineCollection, z } from 'astro:content';
import { glob } from 'astro/loaders';

// Blog ("papyrus"). One markdown file per post; the file name is the URL slug.
const blog = defineCollection({
  loader: glob({ pattern: '**/*.md', base: './src/content/blog' }),
  schema: z.object({
    title: z.string(),
    date: z.coerce.date(),
    description: z.string().optional(),
    tags: z.array(z.string()).default([]),
    author: z.string().optional(),
    affiliation: z.string().optional(),
    draft: z.boolean().default(false),
  }),
});

export const collections = { blog };
