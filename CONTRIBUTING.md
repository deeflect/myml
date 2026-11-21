# Contributing to MyML

Thanks for helping open up language models in the browser.

## Local Setup

```bash
git clone https://github.com/deeflect/myml.git
cd myml
npm install
npm run dev
```

MyML runs in any WebGPU-capable browser (Chrome, Edge, Arc, or Safari with WebGPU enabled).

## Verification

Before opening a pull request, make sure typechecking, production bundling, and the full Vitest suite pass:

```bash
npm run typecheck
npm run build
npm test
```

## Architecture Conventions

- **Engine (`src/engine/`):** Pure TypeScript and core WGSL (`wgsl.ts`) with zero runtime ML frameworks or WASM dependencies. Every GPU feature should have a deterministic CPU counterpart in `reference.ts` covered by `tests/engine.test.ts` or `tests/sandbox.test.ts`.
- **ELI5 coverage (`src/content/guide.ts`):** Every new user-facing slider, toggle, metric, or tool should include an inline `<InfoTip topic="..." />` backed by a plain-English entry in `src/content/guide.ts`. An automated test in `tests/engine.test.ts` enforces that every `InfoTip` resolves to a complete Learn article.
- **UI language (`src/styles/`):** Keep the interface calm, dark-surface hardware aesthetic (`#0A0A0B` canvas, `#121214` surface, single `#D71921` accent, `Doto` numerals, `Geist` UI, `IBM Plex Mono` metadata) with mobile `< 900px` responsiveness.

## Pull Requests

1. Keep changes focused and minimal.
2. Add or update unit tests in `tests/` for any new engine math, tokenizer, sampler, or GGUF logic.
3. Verify zero console errors in a WebGPU browser when touching UI or GPU pipelines.
