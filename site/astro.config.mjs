import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'astro/config';
import tailwindcss from '@tailwindcss/vite';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { remarkRewriteRepoLinks } from './src/plugins/remark-rewrite-links.mjs';
import { remarkInteractiveWidgets } from './src/plugins/remark-interactive-widgets.mjs';
import { rehypeCardGallery } from './src/plugins/rehype-card-gallery.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..');

export default defineConfig({
  site: 'https://ruY9527.github.io',
  base: '/learn_plan',
  vite: {
    plugins: [tailwindcss()],
  },
  markdown: {
    remarkPlugins: [remarkMath, remarkInteractiveWidgets, [remarkRewriteRepoLinks, { base: '/learn_plan', repoRoot }]],
    rehypePlugins: [rehypeKatex, rehypeCardGallery],
    shikiConfig: {
      themes: {
        light: 'github-light',
        dark: 'github-dark-dimmed',
      },
      wrap: true,
    },
  },
});
