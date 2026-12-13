<div align="center">

<a href="https://myml.deeflect.com">
  <img src="./public/og.png" alt="MyML — Run a model with the hood open. Browser WebGPU GGUF inference, activation steering, Logit Lens, and LoRA studio." width="100%" />
</a>

<br />
<br />

# MyML

**Run real LLMs on your GPU in the browser — with the hood open.**

*Steer live thoughts, inspect every transformer layer, fork individual words, prune weights, and train LoRA adapters locally via WebGPU. Zero servers. Zero API keys. Zero ML frameworks.*

<p>
  <a href="https://myml.deeflect.com"><img src="https://img.shields.io/badge/Live_App-myml.deeflect.com-D71921?style=flat-square" alt="Live App" /></a>
  <a href="https://github.com/deeflect/myml/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/deeflect/myml/ci.yml?style=flat-square&label=CI" alt="CI Status" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-19191C?style=flat-square" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/Engine-Pure_TS_%2B_WGSL-19191C?style=flat-square" alt="Pure TypeScript + WGSL" />
  <img src="https://img.shields.io/badge/Privacy-100%25_Local_WebGPU-19191C?style=flat-square" alt="100% Local WebGPU" />
</p>

**[Launch Live App →](https://myml.deeflect.com)** · **[Features](#what-you-can-do-inside-a-running-llm)** · **[Supported Models](#supported-models--hugging-face-gguf-loader)** · **[Engine Architecture](#pure-typescript--core-wgsl-engine)** · **[Quickstart](#quickstart)** · **[llms.txt](https://myml.deeflect.com/llms.txt)**

</div>

---

## Why MyML?

Most AI tools hand you a text box over a locked cloud API. Even local chat apps still treat the model as a black box.

**MyML pops the hood while the engine is running.** It downloads real `.gguf` weights straight from Hugging Face (or your disk) into your browser's OPFS cache, runs every matrix multiply on your GPU with hand-written core WGSL compute shaders, and gives you tactile hardware-style controls over activations, attention heads, weights, sampling, and LoRA fine-tuning — with **plain-English ELI5 explanations on every single knob**.

| Capability | Cloud AI APIs | Local Chat UIs | **MyML** |
|---|:---:|:---:|:---:|
| Zero install — runs in any WebGPU browser | ✓ | ✗ | **✓** |
| 100% private — prompts & weights never leave your GPU | ✗ | ✓ | **✓** |
| Live activation steering dials, CAST triggers & 2D XY pad | ✗ | ✗ | **✓** |
| Click any generated word to inspect top-5 & fork the timeline | ✗ | ✗ | **✓** |
| Logit Lens, Direct Logit Attribution, Layer Skip/Loop & Head Muting | ✗ | ✗ | **✓** |
| Live weight abliteration, bit-crushing, Wanda pruning & LoRA training | ✗ | ✗ | **✓** |
| Inline ELI5 `?` tooltips + 69-topic interactive Learn library | ✗ | ✗ | **✓** |

---

## Visual Tour

### Live Dials, 3-Column Spectrum Sweep, Mood Stethoscope & CAST Triggers
Drag behavior dials (`Directness`, `Skepticism`, `Corporate caution`, `Lateral thinking`, or custom dials taught from examples), run a live **`−1.5 / 0.0 / +1.5` Spectrum Sweep**, watch **passive Mood Stethoscope meters** read every dial's residual alignment in real time, and gate dials conditionally with **CAST triggers**.

![MyML Chat with live 3-column Dial Spectrum Sweep, Mood Stethoscope meters, and CAST conditional trigger drawer running Qwen3 0.6B at 105 t/s](./docs/screenshots/hero-chat-sweep.png)

### Token Multiverse — Click Any Word to Fork Reality
Click any token in the latest reply to inspect the model's **top-5 runner-up words and probabilities**, then pick an alternate word to rewind KV state and stream a brand-new timeline from that exact point — or jump straight into **Inside** for that word.

![MyML Token Multiverse click-to-fork popover showing top-5 word probabilities live on WebGPU](./docs/screenshots/token-fork.png)

### Inside — Live Logit Lens, Direct Logit Attribution & Architecture Surgery
Watch certainty build across every transformer layer, see whether Attention or MLP pushed the chosen word up or down, and perform live surgery (**Skip**, **Once**, or **Twice** per layer, plus per-head muting) without reloading the model.

![MyML Inside X-Ray view showing layer-by-layer Logit Lens certainty, Direct Logit Attribution, and layer surgery controls](./docs/screenshots/inside-xray.png)

### Lab — 2D XY Personality Pad & Entropix Sampling Workbench
Blend up to four steering vectors continuously on a tactile **2D XY dot-matrix pad** (SLERP / Linear, apply live or mint into a single dial), merge LoRAs with **TIES / DARE**, or sculpt generation live with **Entropix**, **Min-P**, **Top-nσ**, **DRY**, **XTC**, and **Word Ban (`−∞`) / Word Magnet (`+4`)**.

<table>
  <tr>
    <td width="50%">
      <img src="./docs/screenshots/lab-blend-xy.png" alt="MyML Lab Blend 2D XY Personality Pad" />
      <p align="center"><sub><strong>Lab → Blend:</strong> 2D XY Personality Pad with live 4-corner bilinear weights</sub></p>
    </td>
    <td width="50%">
      <img src="./docs/screenshots/lab-sampling.png" alt="MyML Lab Sampling Workbench with Entropix, DRY, XTC, and Word Ban/Magnet" />
      <p align="center"><sub><strong>Lab → Sampling:</strong> Live entropy regimes, Min-P, Top-nσ, DRY, XTC &amp; Word Ban/Magnet</sub></p>
    </td>
  </tr>
</table>

### Zero-Friction Onboarding & Hugging Face GGUF Loader
Pick a curated recent model, search or paste any Hugging Face GGUF repository/URL (with upfront architecture & quantization compatibility checks), or drop a local `.gguf` file from disk.

![MyML first-entry onboarding screen with curated presets and inline Hugging Face GGUF loader](./docs/screenshots/onboarding.png)

---

## What You Can Do Inside a Running LLM

### 1. Chat & Live Steering
- **Behavior Dials (CAA):** Extract or use built-in contrastive steering vectors across configurable transformer layer bands with optional **L2 residual-norm preservation**.
- **Token Multiverse (Click-to-Fork):** Click any word to see its top-5 candidate tokens + percentages and branch generation from any alternate choice.
- **Dial Spectrum Sweep:** Stream the same prompt at `−1.5`, `0.0`, and `+1.5` side-by-side in 3 columns.
- **Live Mood Stethoscope (`Meters`):** Piggybacks a 4 KB middle-layer residual readback onto the existing GPU submit to display live signed alignment bars for every dial—even dials set to `0.0`.
- **Conditional Dials (CAST):** Trigger a dial automatically only when another concept direction fires above your chosen threshold.
- **Think Mode (`<think>`):** Toggle hybrid-thinking scratchpads on supported models (`Qwen3`, `SmolLM3`) with collapsible, clickable thought tokens.
- **Bake into Model (Weight Abliteration):** Permanently orthogonalize or bake steering directions into `attn_output` and `ffn_down` GPU weights, or export as a `llama.cpp`-compatible **Control Vector `.gguf`** or shareable `#patch=` URL.

### 2. Inside (X-Ray & Live Surgery)
- **Logit Lens:** Inspect top-K predicted words and certainty across sampled layers for any generated token (computed on demand in ~130 ms so chat stays fast).
- **Direct Logit Attribution (DLA):** Decompose how much each layer's Attention block vs. MLP block promoted or suppressed the output token.
- **Live Architecture Surgery:** Bypass any layer (`Skip`), run a layer `Twice` (layer loop), or mute individual attention heads on the fly.

### 3. Lab (10 Mechanistic Interpretability & Editing Tools)
| Group | Tool | What it does |
|---|---|---|
| **Find** | **Neurons** | Search MLP down-projection neurons by concept word, inspect promoted/suppressed tokens, **Mute / Normal / Boost** live, or mount as a Chat dial |
| **Find** | **Weight Axes** | Extract top **SVD** principal axes directly from layer weights and mount any axis as a dial |
| **Find** | **Word Math** | Run `token_embd` vector arithmetic (`king − man + woman`) directly on the model's embedding table |
| **Edit** | **Transplant** | Causal **Activation Patching** (`Prompt A → Prompt B`) across chosen layer spans to trace where facts live |
| **Edit** | **Compress** | Live **8 / 4 / 3 / 2 / 1-bit** weight degradation and **Wanda** activation-weighted pruning, with 1-click weight restore |
| **Edit** | **Blend** | **2D XY Personality Pad** for up to 4 dials, **SLERP / Linear** blending, and **Linear / TIES / DARE** LoRA adapter merging |
| **Edit** | **Features** | Single-layer **Sparse Autoencoder (SAE)** feature inspection (synthetic or uploaded `.safetensors`) with live feature clamping |
| **Generate** | **Sampling** | **Entropix** adaptive sampling, **Min-P**, **Top-nσ**, **DRY**, **XTC**, plus **Word Ban (`−∞`)** & **Word Magnet (`+4`)** logit bias |
| **Train** | **Dataset** | Load `.jsonl` / `.txt` datasets, scan per-token **Surprise Heatmaps**, and run base vs. sculpted **Perplexity Eval** |
| **Train** | **Fine-tune** | Live in-browser **Rank-4 LoRA** training (AdamW), fuse directly into GPU weights, and export standard **`.safetensors`** |

### 4. Physics & Learn
- **Settings → Physics:** Warp positional encoding frequency live with **RoPE time-warp** (`0.25×`–`4.00×`) or inject middle-layer Gaussian residual noise with **Thought fever** (`σ` `0.00`–`0.60`).
- **69-Topic ELI5 Learn Library:** Every single slider, toggle, metric, and ML term has a `?` tooltip explaining it in plain English with an everyday analogy—backed by an automated test verifying 100% tooltip-to-guide coverage.
- **OPFS Persistence & Portable Exports:** Automatic workspace auto-save, named snapshots, `.myml.json` workspace backup/restore, `llama.cpp` Control Vector `.gguf`, LoRA `.safetensors`, and compact base64url `#patch=` links.

---

## Supported Models & Hugging Face GGUF Loader

MyML's pure TypeScript + WGSL engine supports **Qwen3** (QK-norm), **Llama 3.x**, **SmolLM3** (NoPE every 4th layer), and **Qwen2 / Qwen2.5** architectures across **`Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `Q4_0`, `F16`, and `BF16`** quantizations.

| Curated Preset | Architecture | Quant | Size | Highlights |
|---|---|---|---:|---|
| **Qwen3 0.6B** *(Fastest)* | `qwen3` (QK-norm) | `Q4_K_M` | ~378 MB | Fast starter model (64 to 87 t/s logged on Apple Silicon WebGPU), `<think>` toggle |
| **Llama 3.2 1B Instruct** | `llama` | `Q4_K_M` | ~770 MB | Crisp general instruction following |
| **Qwen3 1.7B** | `qwen3` (QK-norm) | `Q4_K_M` | ~1.03 GB | Stronger reasoning & `<think>` trace |
| **SmolLM3 3B** | `smollm3` (NoPE) | `Q4_K_M` | ~1.78 GB | Hybrid NoPE every 4th layer + `<think>` trace |
| **Any Hugging Face GGUF** | `qwen3` / `llama` / `smollm3` / `qwen2` | Supported quants | Any (VRAM-bound) | Paste `owner/repo`, HF URL, direct `.gguf` link, search HF inline, or open from local disk |

Sizes are download sizes. At load, quantized matrices are repacked into aligned 8-bit blocks (32 int8 weights plus one f32 scale, see `src/engine/dequant.ts`), so a `Q4_K_M` model takes close to twice its file size in GPU memory, about the same as a `Q8_0` model.

---

## Pure TypeScript + Core-WGSL Engine

Zero runtime ML libraries. Zero WASM. Only `react`, `react-dom`, and `lucide-react` in `dependencies`.

```text
src/
├── engine/
│   ├── gguf.ts          # GGUF v2/v3 parser, writer & Control Vector GGUF v3 interop
│   ├── dequant.ts       # F16/BF16/Q4_0/Q8_0/Q4_K/Q5_K/Q6_K dequantizer & aligned Q8_0_A repacker
│   ├── tokenizer.ts     # Pure TS GPT-2 byte-BPE & SentencePiece tokenizer + streaming UTF-8 + ChatML/<think>
│   ├── wgsl.ts          # Core WGSL compute kernels (coalesced 4-row Q8 matvec, RoPE, GQA, SwiGLU, RMSNorm, CAST)
│   ├── webgpu-model.ts  # Single-compute-pass/token WebGPU executor, zero-alloc static bind groups, batched tracing
│   ├── reference.ts     # Deterministic CPU reference transformer (parity tested against every engine feature)
│   ├── steering.ts      # CAA (diff-mean / PCA), Fisher separability, optimal band selection, #patch= codec
│   ├── sampler.ts       # O(V) Entropix, Min-P, Top-nσ, DRY, XTC & word-level logitBias
│   ├── autopsy.ts       # MLP concept neuron search, layer Weight SVD & token_embd word math
│   ├── sandbox.ts       # Activation Patching (A→B) & Wanda activation-weighted pruning
│   ├── breeder.ts       # Multi-vector SLERP/Linear dial blending & Linear/TIES/DARE LoRA merging
│   ├── lora.ts          # In-browser Rank-4 LoRA training (AdamW), GPU fusion & .safetensors export
│   ├── sae.ts           # Single-layer Sparse Autoencoder loader & feature clamping
│   ├── dataset.ts       # .jsonl/.txt parser, token Surprise Heatmap & perplexity eval harness
│   ├── catalog.ts       # Curated presets & Hugging Face GGUF search/repo/quant validator
│   └── cache.ts         # OPFS model cache, auto-save workspace & named snapshots
├── components/          # Unified Nothing OS shell: Onboarding, Chat, Inside, 10-tool Lab, Learn & Drawers
├── content/guide.ts     # 69 ELI5 topics powering every inline ? tooltip and the Learn library
└── styles/              # Design tokens & responsive desktop/mobile (< 900px) stylesheet
```

### Key GPU Optimizations
- **Coalesced 4-Row Q8 Matvec (`WGSL_Q8_MATVEC`):** `@workgroup_size(32, 2)` (2 warps × 2 rows/warp = 4 rows/workgroup) reusing `vec4<f32>` input loads across rows in registers with `extractBits` unpacking and 2D dispatch for 152k-vocab models.
- **Single Compute Pass per Token:** Static per-layer `GPUBindGroup`s are cached once at model load (0 allocations per token) and dispatched inside one `GPUComputePassEncoder` + one `queue.submit()`.
- **Packed Zero-Flush Steering & Noise Pool:** All active dials, CAST conditional vectors, and Thought Fever perturbations pack into one `steerPoolBuf` with per-layer offsets.
- **Pipelined Prefill & On-Demand X-Ray:** Prompt prefill skips unneeded final logits (`skipLogits`), and Inside Logit Lens / DLA runs on demand with single-readback staging buffers.

---

## Quickstart

Requires **Node.js 20+** and a **WebGPU-capable browser** (Chrome, Edge, Arc, or Safari with WebGPU enabled).

```bash
git clone https://github.com/deeflect/myml.git
cd myml
npm install
npm run dev
```

Open the printed local URL, pick **Qwen3 0.6B** (or paste any compatible Hugging Face GGUF repo), and start steering.

### Scripts

```bash
npm run dev        # Start Vite dev server
npm run typecheck  # Strict TypeScript check (noUnusedLocals + noUnusedParameters)
npm run build      # Typecheck + production bundle to dist/
npm test           # Run all 47 Vitest engine, sandbox & InfoTip ELI5 coverage tests
```

### Deploy Your Own Copy

MyML is a 100% static Vite app (`dist/`) with a ready-to-use [`vercel.json`](./vercel.json):

```bash
npx vercel --prod
```

---

## FAQ

<details>
<summary><strong>Does MyML send my prompts, replies, or models to any server?</strong></summary>

No. Model weights download directly from Hugging Face (or open from your local disk), cache inside your browser's Origin Private File System (OPFS), and execute locally on your GPU via WebGPU. Nothing is sent to a backend server.
</details>

<details>
<summary><strong>Why WebGPU instead of WebAssembly or a Python backend?</strong></summary>

WebGPU gives direct compute-shader access to your local GPU inside any modern browser tab with zero setup. Qwen3 0.6B logged 64 to 87 tokens/sec on Apple Silicon, which is fast enough for interactive inference, live activation steering, instant word forking, and in-browser LoRA training on a laptop.
</details>

<details>
<summary><strong>Can I export what I build back to llama.cpp or PyTorch?</strong></summary>

Yes. You can export steered dial mixes as spec-compliant **`llama.cpp` Control Vector GGUF v3** files, export trained LoRA adapters as standard **`.safetensors`**, back up full workspaces to **`.myml.json`**, or share a dial directly via a compact `#patch=` URL.
</details>

<details>
<summary><strong>Do I need an ML background to use MyML?</strong></summary>

No. Every control in the app has a quiet `?` tooltip explaining what it does in plain English with an everyday analogy, linked straight to the built-in 69-topic **Learn** tab.
</details>

---

## Contributing & License

Contributions, bug reports, new model architecture support, and interpretability ideas are welcome — see [CONTRIBUTING.md](./CONTRIBUTING.md).

Released under the [MIT License](./LICENSE) by [Deeflect](https://deeflect.com).
