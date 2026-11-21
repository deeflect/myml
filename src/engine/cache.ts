import type {
  ChatMessage,
  LayerLoopConfig,
  LoRAAdapter,
  LoRATrainPair,
  SamplerConfig,
  SteeringChannel,
} from './types.ts';

const MODELS_DIR = 'myml-models';
const TRAITS_DIR = 'myml-traits';
const WORKSPACES_DIR = 'myml-workspaces';

function sanitizeKey(key: string): string {
  return key.replace(/[^a-zA-Z0-9._-]/g, '_');
}

async function getOPFSSubdir(
  dirName: string,
  create: boolean,
): Promise<FileSystemDirectoryHandle | null> {
  if (
    typeof navigator === 'undefined' ||
    !navigator.storage ||
    typeof navigator.storage.getDirectory !== 'function'
  ) {
    return null;
  }
  try {
    const root = await navigator.storage.getDirectory();
    return await root.getDirectoryHandle(dirName, { create });
  } catch {
    return null;
  }
}

export function isOPFSAvailable(): boolean {
  return (
    typeof navigator !== 'undefined' &&
    Boolean(navigator.storage) &&
    typeof navigator.storage.getDirectory === 'function'
  );
}

export async function getCachedModel(key: string): Promise<ArrayBuffer | null> {
  const dir = await getOPFSSubdir(MODELS_DIR, false);
  if (!dir) return null;
  try {
    const fh = await dir.getFileHandle(sanitizeKey(key));
    const file = await fh.getFile();
    return await file.arrayBuffer();
  } catch {
    return null;
  }
}

export async function putCachedModel(
  key: string,
  data: ArrayBuffer | Uint8Array,
): Promise<boolean> {
  const dir = await getOPFSSubdir(MODELS_DIR, true);
  if (!dir) return false;
  try {
    const fh = await dir.getFileHandle(sanitizeKey(key), { create: true });
    const writable = await fh.createWritable();
    const slice =
      data instanceof Uint8Array
        ? data.slice().buffer
        : data.slice(0);
    await writable.write(slice);
    await writable.close();
    return true;
  } catch {
    return false;
  }
}

export async function deleteCachedModel(key: string): Promise<void> {
  const dir = await getOPFSSubdir(MODELS_DIR, false);
  if (!dir) return;
  try {
    await dir.removeEntry(sanitizeKey(key));
  } catch {
    // Ignore missing entries.
  }
}

export async function listCachedModels(): Promise<
  Array<{ key: string; size: number }>
> {
  const dir = await getOPFSSubdir(MODELS_DIR, false);
  if (!dir) return [];
  const results: Array<{ key: string; size: number }> = [];
  const iterable = dir as unknown as {
    entries?: () => AsyncIterableIterator<[string, FileSystemHandle]>;
  };
  if (typeof iterable.entries !== 'function') return results;

  for await (const [name, handle] of iterable.entries()) {
    if (handle.kind === 'file') {
      const file = await (handle as FileSystemFileHandle).getFile();
      results.push({ key: name, size: file.size });
    }
  }
  return results;
}

// ---------------------------------------------------------------------------
// Cached steering trait vectors per model
// ---------------------------------------------------------------------------

interface SerializedChannel {
  id: string;
  label: string;
  leftLabel: string;
  rightLabel: string;
  alpha: number;
  mode: 'add' | 'abliterate';
  layerStart: number;
  layerEnd: number;
  normPreserve: boolean;
  separability: number[];
  source: 'builtin' | 'minted' | 'imported';
  vectorsBase64: string[];
}

function f32ToBase64(arr: Float32Array): string {
  const bytes = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function base64ToF32(b64: string): Float32Array {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

export function serializeSteeringChannels(
  channels: SteeringChannel[],
): string {
  const payload: SerializedChannel[] = channels.map((c) => ({
    id: c.id,
    label: c.label,
    leftLabel: c.leftLabel,
    rightLabel: c.rightLabel,
    alpha: c.alpha,
    mode: c.mode,
    layerStart: c.layerStart,
    layerEnd: c.layerEnd,
    normPreserve: c.normPreserve,
    separability: c.separability,
    source: c.source,
    vectorsBase64: c.vectors.map(f32ToBase64),
  }));
  return JSON.stringify(payload);
}

export function deserializeSteeringChannels(json: string): SteeringChannel[] {
  const parsed = JSON.parse(json) as SerializedChannel[];
  return parsed.map((c) => ({
    id: c.id,
    label: c.label,
    leftLabel: c.leftLabel,
    rightLabel: c.rightLabel,
    alpha: c.alpha,
    mode: c.mode,
    layerStart: c.layerStart,
    layerEnd: c.layerEnd,
    normPreserve: c.normPreserve,
    separability: c.separability,
    source: c.source,
    vectors: c.vectorsBase64.map(base64ToF32),
  }));
}

export async function getCachedTraits(
  modelId: string,
): Promise<SteeringChannel[] | null> {
  const key = `${sanitizeKey(modelId)}.traits.json`;
  const dir = await getOPFSSubdir(TRAITS_DIR, false);
  if (dir) {
    try {
      const fh = await dir.getFileHandle(key);
      const text = await (await fh.getFile()).text();
      return deserializeSteeringChannels(text);
    } catch {
      return null;
    }
  }
  if (typeof localStorage !== 'undefined') {
    const raw = localStorage.getItem(`myml:traits:${key}`);
    return raw ? deserializeSteeringChannels(raw) : null;
  }
  return null;
}

export async function putCachedTraits(
  modelId: string,
  channels: SteeringChannel[],
): Promise<boolean> {
  const key = `${sanitizeKey(modelId)}.traits.json`;
  const json = serializeSteeringChannels(channels);
  const dir = await getOPFSSubdir(TRAITS_DIR, true);
  if (dir) {
    try {
      const fh = await dir.getFileHandle(key, { create: true });
      const writable = await fh.createWritable();
      await writable.write(json);
      await writable.close();
      return true;
    } catch {
      return false;
    }
  }
  if (typeof localStorage !== 'undefined') {
    try {
      localStorage.setItem(`myml:traits:${key}`, json);
      return true;
    } catch {
      return false;
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
// Persistent Workspace Snapshots (auto-save + named slots + .myml.json export)
// ---------------------------------------------------------------------------

export interface BakedDialRecipe {
  channelId: string;
  beta: number;
  layerStart: number;
  layerEnd: number;
}

export interface WorkspaceSnapshot {
  version: 1;
  id: string;
  name: string;
  modelId: string;
  nLayer: number;
  nEmbd: number;
  savedAt: number;
  channels: SteeringChannel[];
  abliteratedIds: string[];
  bakedRecipe: BakedDialRecipe[];
  activeBits: number;
  neuronScales: Record<string, 'mute' | 'normal' | 'boost'>;
  bypassedLayers: number[];
  layerLoop: LayerLoopConfig | null;
  mutedHeads: Record<number, number[]>;
  sampler: SamplerConfig;
  maxTokens: number;
  normPreserve: boolean;
  datasetName: string;
  datasetPairs: LoRATrainPair[];
  fineTunePairs: LoRATrainPair[];
  loraAdapter: LoRAAdapter | null;
  loraFused: boolean;
  lastUserPrompt: string;
  lastReplyText: string;
  chatHistory?: ChatMessage[];
}

export interface WorkspaceSnapshotSummary {
  id: string;
  name: string;
  modelId: string;
  savedAt: number;
  dialCount: number;
  activeBits: number;
  hasLoRA: boolean;
  surgeryCount: number;
}

interface SerializedLoRALayer {
  name: string;
  target: 'ffn_down' | 'lm_head';
  layer?: number;
  rank: number;
  alpha: number;
  dIn: number;
  dOut: number;
  ABase64: string;
  BBase64: string;
}

interface SerializedLoRAAdapter {
  rank: number;
  alpha: number;
  architecture: string;
  layers: SerializedLoRALayer[];
}

interface SerializedWorkspaceSnapshot
  extends Omit<WorkspaceSnapshot, 'channels' | 'loraAdapter'> {
  channels: SerializedChannel[];
  loraAdapter: SerializedLoRAAdapter | null;
}

export function serializeWorkspaceSnapshot(snap: WorkspaceSnapshot): string {
  const payload: SerializedWorkspaceSnapshot = {
    ...snap,
    channels: snap.channels.map((c) => ({
      id: c.id,
      label: c.label,
      leftLabel: c.leftLabel,
      rightLabel: c.rightLabel,
      alpha: c.alpha,
      mode: c.mode,
      layerStart: c.layerStart,
      layerEnd: c.layerEnd,
      normPreserve: c.normPreserve,
      separability: c.separability,
      source: c.source,
      vectorsBase64: c.vectors.map(f32ToBase64),
    })),
    loraAdapter: snap.loraAdapter
      ? {
          rank: snap.loraAdapter.rank,
          alpha: snap.loraAdapter.alpha,
          architecture: snap.loraAdapter.architecture,
          layers: snap.loraAdapter.layers.map((l) => ({
            name: l.name,
            target: l.target,
            layer: l.layer,
            rank: l.rank,
            alpha: l.alpha,
            dIn: l.dIn,
            dOut: l.dOut,
            ABase64: f32ToBase64(l.A),
            BBase64: f32ToBase64(l.B),
          })),
        }
      : null,
  };
  return JSON.stringify(payload);
}

export function deserializeWorkspaceSnapshot(json: string): WorkspaceSnapshot {
  const raw = JSON.parse(json) as SerializedWorkspaceSnapshot;
  if (!raw || raw.version !== 1 || !Array.isArray(raw.channels)) {
    throw new Error('Invalid MyML workspace snapshot file');
  }
  return {
    ...raw,
    channels: raw.channels.map((c) => ({
      id: c.id,
      label: c.label,
      leftLabel: c.leftLabel,
      rightLabel: c.rightLabel,
      alpha: c.alpha,
      mode: c.mode,
      layerStart: c.layerStart,
      layerEnd: c.layerEnd,
      normPreserve: c.normPreserve,
      separability: c.separability,
      source: c.source,
      vectors: c.vectorsBase64.map(base64ToF32),
    })),
    loraAdapter: raw.loraAdapter
      ? {
          rank: raw.loraAdapter.rank,
          alpha: raw.loraAdapter.alpha,
          architecture: raw.loraAdapter.architecture,
          layers: raw.loraAdapter.layers.map((l) => ({
            name: l.name,
            target: l.target,
            layer: l.layer,
            rank: l.rank,
            alpha: l.alpha,
            dIn: l.dIn,
            dOut: l.dOut,
            A: base64ToF32(l.ABase64),
            B: base64ToF32(l.BBase64),
          })),
        }
      : null,
  };
}

export function summarizeSnapshot(
  snap: WorkspaceSnapshot,
): WorkspaceSnapshotSummary {
  const mutedCount = Object.values(snap.mutedHeads).reduce(
    (acc, list) => acc + list.length,
    0,
  );
  return {
    id: snap.id,
    name: snap.name,
    modelId: snap.modelId,
    savedAt: snap.savedAt,
    dialCount: snap.channels.length,
    activeBits: snap.activeBits,
    hasLoRA: snap.loraAdapter !== null,
    surgeryCount:
      snap.bypassedLayers.length +
      (snap.layerLoop ? 1 : 0) +
      mutedCount +
      snap.bakedRecipe.length,
  };
}

async function writeTextStore(key: string, text: string): Promise<boolean> {
  const safe = sanitizeKey(key);
  const dir = await getOPFSSubdir(WORKSPACES_DIR, true);
  if (dir) {
    try {
      const fh = await dir.getFileHandle(safe, { create: true });
      const writable = await fh.createWritable();
      await writable.write(text);
      await writable.close();
      return true;
    } catch {
      // fall through to localStorage
    }
  }
  if (typeof localStorage !== 'undefined') {
    try {
      localStorage.setItem(`myml:ws:${safe}`, text);
      return true;
    } catch {
      return false;
    }
  }
  return false;
}

async function readTextStore(key: string): Promise<string | null> {
  const safe = sanitizeKey(key);
  const dir = await getOPFSSubdir(WORKSPACES_DIR, false);
  if (dir) {
    try {
      const fh = await dir.getFileHandle(safe);
      return await (await fh.getFile()).text();
    } catch {
      return null;
    }
  }
  if (typeof localStorage !== 'undefined') {
    return localStorage.getItem(`myml:ws:${safe}`);
  }
  return null;
}

async function deleteTextStore(key: string): Promise<void> {
  const safe = sanitizeKey(key);
  const dir = await getOPFSSubdir(WORKSPACES_DIR, false);
  if (dir) {
    try {
      await dir.removeEntry(safe);
    } catch {
      // ignore missing
    }
  }
  if (typeof localStorage !== 'undefined') {
    localStorage.removeItem(`myml:ws:${safe}`);
  }
}

export async function saveAutoWorkspace(
  snap: WorkspaceSnapshot,
): Promise<boolean> {
  return writeTextStore(
    `auto.${snap.modelId}.myml.json`,
    serializeWorkspaceSnapshot(snap),
  );
}

export async function loadAutoWorkspace(
  modelId: string,
): Promise<WorkspaceSnapshot | null> {
  const raw = await readTextStore(`auto.${modelId}.myml.json`);
  if (!raw) return null;
  try {
    return deserializeWorkspaceSnapshot(raw);
  } catch {
    return null;
  }
}

export async function listWorkspaceSnapshots(
  modelId: string,
): Promise<WorkspaceSnapshotSummary[]> {
  const raw = await readTextStore(`index.${modelId}.json`);
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw) as WorkspaceSnapshotSummary[];
    return Array.isArray(parsed)
      ? parsed.sort((a, b) => b.savedAt - a.savedAt)
      : [];
  } catch {
    return [];
  }
}

export async function saveWorkspaceSnapshot(
  snap: WorkspaceSnapshot,
): Promise<WorkspaceSnapshotSummary[]> {
  const ok = await writeTextStore(
    `snap.${snap.modelId}.${snap.id}.myml.json`,
    serializeWorkspaceSnapshot(snap),
  );
  if (!ok) {
    throw new Error('Browser storage is full or unavailable');
  }
  const existing = await listWorkspaceSnapshots(snap.modelId);
  const summary = summarizeSnapshot(snap);
  const next = [summary, ...existing.filter((s) => s.id !== snap.id)].slice(
    0,
    24,
  );
  await writeTextStore(`index.${snap.modelId}.json`, JSON.stringify(next));
  return next;
}

export async function loadWorkspaceSnapshot(
  modelId: string,
  snapId: string,
): Promise<WorkspaceSnapshot | null> {
  const raw = await readTextStore(`snap.${modelId}.${snapId}.myml.json`);
  if (!raw) return null;
  try {
    return deserializeWorkspaceSnapshot(raw);
  } catch {
    return null;
  }
}

export async function deleteWorkspaceSnapshot(
  modelId: string,
  snapId: string,
): Promise<WorkspaceSnapshotSummary[]> {
  await deleteTextStore(`snap.${modelId}.${snapId}.myml.json`);
  const existing = await listWorkspaceSnapshots(modelId);
  const next = existing.filter((s) => s.id !== snapId);
  await writeTextStore(`index.${modelId}.json`, JSON.stringify(next));
  return next;
}
