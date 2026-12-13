/// <reference types="vite/client" />
import { expect, it } from 'vitest';
import html from '../index.html?raw';
import sitemap from '../public/sitemap.xml?raw';
import config from '../vercel.json';

it('publishes only the canonical app URL and leaves unknown paths unmapped', () => {
  const canonical = html.match(/rel="canonical" href="([^"]+)"/)?.[1];
  expect(canonical).toBe('https://myml.deeflect.com/');
  expect(sitemap.match(/<loc>.*?<\/loc>/g)).toEqual([`<loc>${canonical}</loc>`]);
  expect(config.redirects).toContainEqual({ source: '/index.html', destination: '/', permanent: true });
  expect(config).not.toHaveProperty('rewrites');
  expect(html).toMatch(/<div id="root">\s*<main[^>]*>\s*<h1>MyML/);
});
