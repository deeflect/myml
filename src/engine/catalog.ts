import { isSupportedArchitecture } from './gguf.ts';
import type { ModelPreset } from './types.ts';

export const MODEL_PRESETS: ModelPreset[] = [
  {
    id: 'qwen3-0.6b-q4_k_m',
    name: 'Qwen3 0.6B',
    family: 'qwen3',
    quant: 'Q4_K_M',
    sizeMB: 378,
    repo: 'unsloth/Qwen3-0.6B-GGUF',
    filename: 'Qwen3-0.6B-Q4_K_M.gguf',
    url: 'https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf',
    description:
      'Fastest download & minting loop. 28 layers, Qwen3 GQA + QK-norm, Q4_K_M.',
    defaultContext: 2048,
  },
  {
    id: 'llama-3.2-1b-q4_k_m',
    name: 'Llama 3.2 1B Instruct',
    family: 'llama',
    quant: 'Q4_K_M',
    sizeMB: 770,
    repo: 'bartowski/Llama-3.2-1B-Instruct-GGUF',
    filename: 'Llama-3.2-1B-Instruct-Q4_K_M.gguf',
    url: 'https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf',
    description:
      'Snappy 16-layer Meta Llama 3.2 instruct model. Crisp chat format, Q4_K_M.',
    defaultContext: 2048,
  },
  {
    id: 'qwen3-1.7b-q4_k_m',
    name: 'Qwen3 1.7B',
    family: 'qwen3',
    quant: 'Q4_K_M',
    sizeMB: 1056,
    repo: 'unsloth/Qwen3-1.7B-GGUF',
    filename: 'Qwen3-1.7B-Q4_K_M.gguf',
    url: 'https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf',
    description:
      'Sharpest steering separation & reasoning under 2B. 28 layers, Qwen3 QK-norm.',
    defaultContext: 2048,
  },
  {
    id: 'smollm3-3b-q4_k_m',
    name: 'SmolLM3 3B',
    family: 'smollm3',
    quant: 'Q4_K_M',
    sizeMB: 1827,
    repo: 'ggml-org/SmolLM3-3B-GGUF',
    filename: 'SmolLM3-Q4_K_M.gguf',
    url: 'https://huggingface.co/ggml-org/SmolLM3-3B-GGUF/resolve/main/SmolLM3-Q4_K_M.gguf',
    description:
      'Hugging Face 3B open model. 36 layers with hybrid NoPE attention, Q4_K_M.',
    defaultContext: 2048,
  },
];

// ---------------------------------------------------------------------------
// Hugging Face GGUF discovery & loader helpers
// ---------------------------------------------------------------------------

export type ParsedHFInput =
  | {
      kind: 'direct-url';
      url: string;
      filename: string;
      repo?: string;
      name: string;
    }
  | { kind: 'repo'; repo: string }
  | { kind: 'search'; query: string };

export interface GGUFQuantClassification {
  quant: string;
  supported: boolean;
  reason?: string;
  rank: number;
}

export interface HFGGUFFile {
  path: string;
  filename: string;
  sizeBytes: number;
  sizeMB: number;
  url: string;
  quant: string;
  supported: boolean;
  reason?: string;
  rank: number;
}

export interface HFRepoInspection {
  repo: string;
  architecture: string | null;
  archSupported: boolean | null;
  params: number | null;
  contextLength: number | null;
  files: HFGGUFFile[];
}

export interface HFSearchHit {
  repo: string;
  downloads: number;
  architecture: string | null;
  archSupported: boolean | null;
}

const CUSTOM_MODELS_KEY = 'myml:custom-hf-models:v1';

const SUPPORTED_QUANT_RANK: Record<string, number> = {
  Q4_K_M: 1,
  Q5_K_M: 2,
  Q6_K: 3,
  Q8_0: 4,
  Q4_K_S: 5,
  Q5_K_S: 6,
  Q4_0: 7,
  F16: 8,
  BF16: 9,
  F32: 10,
};

function cleanModelTitle(raw: string): string {
  return raw
    .replace(/\.gguf$/i, '')
    .replace(/[-_](GGUF)$/i, '')
    .replace(/[-_](Q\d(?:_[A-Z0-9]+)*|IQ\d_[A-Z0-9]+|F16|BF16|F32|UD-[A-Z0-9_]+)$/i, '')
    .replace(/[_-]+/g, ' ')
    .trim();
}

export function classifyGGUFQuant(filename: string): GGUFQuantClassification {
  const base = filename.split('/').pop() ?? filename;
  if (/mmproj/i.test(base)) {
    return {
      quant: 'mmproj',
      supported: false,
      reason: 'Vision projector (not an LLM)',
      rank: 999,
    };
  }
  if (/-\d{5}-of-\d{5}\.gguf$/i.test(base)) {
    return {
      quant: 'SPLIT',
      supported: false,
      reason: 'Multi-part shard unsupported',
      rank: 998,
    };
  }
  if (/(?:^|[-_.])UD[-_]/i.test(base)) {
    return {
      quant: 'UD',
      supported: false,
      reason: 'Dynamic mix (uses IQ/Q3 tensors)',
      rank: 200,
    };
  }
  const armRepack = base.match(/(Q4_0_\d+_\d+)/i);
  if (armRepack) {
    return {
      quant: armRepack[1].toUpperCase(),
      supported: false,
      reason: 'CPU ARM-repacked quant',
      rank: 210,
    };
  }
  const iqMatch = base.match(/(IQ\d_[A-Z0-9]+)/i);
  if (iqMatch) {
    return {
      quant: iqMatch[1].toUpperCase(),
      supported: false,
      reason: 'IQ quant unsupported in WebGPU',
      rank: 220,
    };
  }
  const qMatch = base.match(
    /(?:^|[-_.])(Q4_K_M|Q4_K_S|Q5_K_M|Q5_K_S|Q6_K_L|Q6_K|Q8_0|Q4_0|F16|BF16|F32|Q2_K(?:_[A-Z]+)?|Q3_K(?:_[A-Z]+)?|Q4_1|Q5_0|Q5_1)(?:[-_.]|$)/i,
  );
  if (qMatch) {
    const q = qMatch[1].toUpperCase();
    // Q6_K_L uses Q6_K + Q8_0 embeddings, both supported.
    const normalized = q === 'Q6_K_L' ? 'Q6_K' : q;
    const rank = SUPPORTED_QUANT_RANK[normalized];
    if (rank !== undefined) {
      return { quant: q, supported: true, rank };
    }
    return {
      quant: q,
      supported: false,
      reason: `${q} quant unsupported in WebGPU`,
      rank: 230,
    };
  }
  return { quant: 'GGUF', supported: true, rank: 50 };
}

export function parseHuggingFaceInput(raw: string): ParsedHFInput {
  const trimmed = raw.trim();
  if (!trimmed) {
    return { kind: 'search', query: '' };
  }

  // Direct URL (HF resolve/blob link or any direct .gguf URL)
  if (/^https?:\/\//i.test(trimmed)) {
    const hfFileMatch = trimmed.match(
      /^https?:\/\/(?:www\.)?huggingface\.co\/([^/\s]+\/[^/\s]+)\/(?:resolve|blob)\/([^/\s]+)\/(.+\.gguf)(?:\?.*)?$/i,
    );
    if (hfFileMatch) {
      const repo = hfFileMatch[1];
      const rev = hfFileMatch[2];
      const filePath = hfFileMatch[3];
      const filename = filePath.split('/').pop() ?? filePath;
      return {
        kind: 'direct-url',
        url: `https://huggingface.co/${repo}/resolve/${rev}/${filePath}`,
        filename,
        repo,
        name: cleanModelTitle(filename) || repo.split('/')[1] || filename,
      };
    }

    const hfRepoMatch = trimmed.match(
      /^https?:\/\/(?:www\.)?huggingface\.co\/([^/\s]+\/[^/\s]+)(?:\/(?:tree|blob)\/[^/\s]+)?\/?(?:\?.*)?$/i,
    );
    if (hfRepoMatch) {
      return { kind: 'repo', repo: hfRepoMatch[1].replace(/\/$/, '') };
    }

    if (/\.gguf(?:\?.*)?$/i.test(trimmed)) {
      const cleanPath = trimmed.split('?')[0];
      const filename = cleanPath.split('/').pop() ?? 'model.gguf';
      return {
        kind: 'direct-url',
        url: trimmed,
        filename,
        name: cleanModelTitle(filename) || filename,
      };
    }
  }

  // Shorthand owner/repo (no whitespace, single slash)
  if (/^[a-zA-Z0-9._-]+\/[a-zA-Z0-9._-]+$/.test(trimmed)) {
    return { kind: 'repo', repo: trimmed };
  }

  return { kind: 'search', query: trimmed };
}

export async function inspectHuggingFaceRepo(
  repo: string,
  signal?: AbortSignal,
): Promise<HFRepoInspection> {
  const [metaRes, treeRes] = await Promise.all([
    fetch(`https://huggingface.co/api/models/${repo}`, { signal }),
    fetch(`https://huggingface.co/api/models/${repo}/tree/main?recursive=true`, {
      signal,
    }),
  ]);

  if (!metaRes.ok) {
    throw new Error(
      metaRes.status === 404
        ? `Hugging Face repo "${repo}" not found`
        : `Hugging Face API error (${metaRes.status}) for ${repo}`,
    );
  }

  const meta = (await metaRes.json()) as {
    id?: string;
    gated?: boolean | string;
    gguf?: {
      architecture?: string;
      total?: number;
      context_length?: number;
    };
    siblings?: Array<{ rfilename?: string }>;
  };

  if (meta.gated) {
    throw new Error(
      `"${repo}" is a gated repo on Hugging Face. Pick an open GGUF mirror (e.g. bartowski/ or unsloth/) or load a local .gguf file.`,
    );
  }

  const architecture =
    typeof meta.gguf?.architecture === 'string' ? meta.gguf.architecture : null;
  const archSupported =
    architecture !== null ? isSupportedArchitecture(architecture) : null;

  let rawFiles: Array<{ path: string; size: number }> = [];
  if (treeRes.ok) {
    const entries = (await treeRes.json()) as Array<{
      type?: string;
      path?: string;
      size?: number;
    }>;
    rawFiles = entries
      .filter(
        (e) =>
          e.type === 'file' &&
          typeof e.path === 'string' &&
          e.path.toLowerCase().endsWith('.gguf'),
      )
      .map((e) => ({ path: e.path!, size: Number(e.size ?? 0) }));
  } else if (Array.isArray(meta.siblings)) {
    rawFiles = meta.siblings
      .filter(
        (s) =>
          typeof s.rfilename === 'string' &&
          s.rfilename.toLowerCase().endsWith('.gguf'),
      )
      .map((s) => ({ path: s.rfilename!, size: 0 }));
  }

  const files: HFGGUFFile[] = rawFiles
    .filter((f) => !/mmproj/i.test(f.path))
    .map((f) => {
      const filename = f.path.split('/').pop() ?? f.path;
      const cls = classifyGGUFQuant(filename);
      const sizeMB = f.size > 0 ? Math.round(f.size / (1024 * 1024)) : 0;
      const encodedPath = f.path
        .split('/')
        .map((seg) => encodeURIComponent(seg))
        .join('/');
      return {
        path: f.path,
        filename,
        sizeBytes: f.size,
        sizeMB,
        url: `https://huggingface.co/${repo}/resolve/main/${encodedPath}`,
        quant: cls.quant,
        supported: cls.supported && archSupported !== false,
        reason:
          archSupported === false
            ? `Unsupported architecture (${architecture})`
            : cls.reason,
        rank: cls.rank,
      };
    })
    .sort((a, b) => {
      if (a.supported !== b.supported) return a.supported ? -1 : 1;
      if (a.rank !== b.rank) return a.rank - b.rank;
      return a.sizeBytes - b.sizeBytes;
    });

  return {
    repo: meta.id ?? repo,
    architecture,
    archSupported,
    params: typeof meta.gguf?.total === 'number' ? meta.gguf.total : null,
    contextLength:
      typeof meta.gguf?.context_length === 'number'
        ? meta.gguf.context_length
        : null,
    files,
  };
}

export async function searchHuggingFaceGGUF(
  query: string,
  signal?: AbortSignal,
): Promise<HFSearchHit[]> {
  const q = query.trim();
  if (!q) return [];
  const url = `https://huggingface.co/api/models?search=${encodeURIComponent(q)}&filter=gguf&sort=downloads&direction=-1&limit=14&config=false`;
  const res = await fetch(url, { signal });
  if (!res.ok) {
    throw new Error(`Hugging Face search failed (${res.status})`);
  }
  const items = (await res.json()) as Array<{
    id?: string;
    downloads?: number;
    gated?: boolean | string;
    gguf?: { architecture?: string };
  }>;

  return items
    .filter((m) => typeof m.id === 'string' && !m.gated)
    .map((m) => {
      const arch =
        typeof m.gguf?.architecture === 'string' ? m.gguf.architecture : null;
      return {
        repo: m.id!,
        downloads: Number(m.downloads ?? 0),
        architecture: arch,
        archSupported: arch !== null ? isSupportedArchitecture(arch) : null,
      };
    })
    .slice(0, 10);
}

export function hfFileToPreset(
  repo: string,
  file: HFGGUFFile,
  architecture?: string | null,
): ModelPreset {
  const displayName = cleanModelTitle(file.filename) || repo.split('/')[1] || file.filename;
  const safeId = `hf:${repo}/${file.filename}`.toLowerCase().replace(/[^a-z0-9:/._-]/g, '-');
  return {
    id: safeId,
    name: displayName,
    family: architecture ?? 'gguf',
    quant: file.quant,
    sizeMB: file.sizeMB,
    repo,
    filename: file.filename,
    url: file.url,
    description: `Loaded from Hugging Face (${repo}).`,
    defaultContext: 2048,
  };
}

export function loadSavedCustomModels(): ModelPreset[] {
  if (typeof localStorage === 'undefined') return [];
  try {
    const raw = localStorage.getItem(CUSTOM_MODELS_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as ModelPreset[];
    return Array.isArray(parsed)
      ? parsed.filter((m) => m && typeof m.id === 'string' && typeof m.url === 'string')
      : [];
  } catch {
    return [];
  }
}

export function saveCustomModel(preset: ModelPreset): ModelPreset[] {
  const existing = loadSavedCustomModels().filter(
    (m) => m.id !== preset.id && m.filename !== preset.filename,
  );
  const next = [preset, ...existing].slice(0, 12);
  if (typeof localStorage !== 'undefined') {
    try {
      localStorage.setItem(CUSTOM_MODELS_KEY, JSON.stringify(next));
    } catch {
      // ignore quota errors
    }
  }
  return next;
}

export function removeSavedCustomModel(id: string): ModelPreset[] {
  const next = loadSavedCustomModels().filter((m) => m.id !== id);
  if (typeof localStorage !== 'undefined') {
    try {
      localStorage.setItem(CUSTOM_MODELS_KEY, JSON.stringify(next));
    } catch {
      // ignore
    }
  }
  return next;
}

// ---------------------------------------------------------------------------
// GGUF binary streaming & local file loading
// ---------------------------------------------------------------------------

export interface FetchProgress {
  loaded: number;
  total: number;
}

export async function fetchModelGGUF(
  url: string,
  options?: {
    onProgress?: (progress: FetchProgress) => void;
    signal?: AbortSignal;
  },
): Promise<ArrayBuffer> {
  const response = await fetch(url, { signal: options?.signal });
  if (!response.ok) {
    throw new Error(
      `Failed to fetch GGUF (${response.status} ${response.statusText}): ${url}`,
    );
  }

  const contentLengthHeader = response.headers.get('content-length');
  const total = contentLengthHeader ? Number(contentLengthHeader) : 0;

  if (!response.body) {
    const buf = await response.arrayBuffer();
    options?.onProgress?.({ loaded: buf.byteLength, total: buf.byteLength });
    return buf;
  }

  const reader = response.body.getReader();

  // Pre-allocate exact buffer when Content-Length is known to avoid 2x peak memory.
  if (total > 0 && Number.isFinite(total)) {
    const out = new Uint8Array(total);
    let offset = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (offset + value.byteLength > out.byteLength) {
        // Server sent more bytes than Content-Length; fall back to growing buffer.
        const grown = new Uint8Array(offset + value.byteLength);
        grown.set(out.subarray(0, offset), 0);
        grown.set(value, offset);
        const rest: Uint8Array[] = [grown];
        let totalRead = grown.byteLength;
        options?.onProgress?.({ loaded: totalRead, total: totalRead });
        while (true) {
          const next = await reader.read();
          if (next.done) break;
          rest.push(next.value);
          totalRead += next.value.byteLength;
          options?.onProgress?.({ loaded: totalRead, total: totalRead });
        }
        return concatChunks(rest, totalRead);
      }
      out.set(value, offset);
      offset += value.byteLength;
      options?.onProgress?.({ loaded: offset, total });
    }
    return offset === out.byteLength
      ? out.buffer
      : out.slice(0, offset).buffer;
  }

  const chunks: Uint8Array[] = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    options?.onProgress?.({ loaded, total: 0 });
  }
  return concatChunks(chunks, loaded);
}

function concatChunks(chunks: Uint8Array[], totalBytes: number): ArrayBuffer {
  const out = new Uint8Array(totalBytes);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.byteLength;
  }
  return out.buffer;
}

export async function loadLocalGGUFFile(
  file: File,
  onProgress?: (progress: FetchProgress) => void,
): Promise<ArrayBuffer> {
  onProgress?.({ loaded: 0, total: file.size });
  const buffer = await file.arrayBuffer();
  onProgress?.({ loaded: buffer.byteLength, total: file.size });
  return buffer;
}
