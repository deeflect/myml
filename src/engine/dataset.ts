import type {
  ChatMessage,
  EvalItemResult,
  EvalReport,
  ForwardOptions,
  ForwardResult,
  LoRATrainPair,
  ModelConfig,
  SteeringChannel,
  SurgeryConfig,
  SurpriseReport,
  SurpriseToken,
} from './types.ts';

const utf8Encoder = new TextEncoder();

export interface DatasetModelLike {
  readonly config: ModelConfig;
  readonly maxSeqLen?: number;
  readonly tokenizer: {
    encode(text: string, addBos?: boolean): number[];
    decode(ids: number[], skipSpecial?: boolean): string;
    decodeTokenDisplay(id: number): string;
    formatChat(messages: ChatMessage[], addGenerationPrompt?: boolean): string;
  };
  resetKV(): void;
  forwardToken(
    tokenId: number,
    pos: number,
    channels?: SteeringChannel[],
    options?: ForwardOptions,
  ): Promise<ForwardResult>;
}

function parseCsvRows(raw: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let field = '';
  let inQuotes = false;

  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i];
    if (inQuotes) {
      if (ch === '"') {
        if (raw[i + 1] === '"') {
          field += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ',') {
      row.push(field);
      field = '';
    } else if (ch === '\r') {
      if (raw[i + 1] === '\n') i++;
      row.push(field);
      rows.push(row);
      row = [];
      field = '';
    } else if (ch === '\n') {
      row.push(field);
      rows.push(row);
      row = [];
      field = '';
    } else {
      field += ch;
    }
  }
  if (field.length > 0 || row.length > 0) {
    row.push(field);
    rows.push(row);
  }
  return rows.filter((r) => r.some((cell) => cell.trim().length > 0));
}

function extractRecordPair(
  obj: Record<string, unknown>,
  pairs: LoRATrainPair[],
  rawTexts: string[],
): void {
  const str = (k: string): string | undefined =>
    typeof obj[k] === 'string' ? (obj[k] as string) : undefined;

  // { messages: [{ role, content }, ...] }
  if (Array.isArray(obj.messages)) {
    const msgs = obj.messages.filter(
      (m): m is { role: string; content: string } =>
        Boolean(m) &&
        typeof m === 'object' &&
        typeof (m as Record<string, unknown>).role === 'string' &&
        typeof (m as Record<string, unknown>).content === 'string',
    );
    if (msgs.length > 0) {
      rawTexts.push(msgs.map((m) => `${m.role}: ${m.content}`).join('\n'));
      let lastAsstIdx = -1;
      for (let i = msgs.length - 1; i >= 0; i--) {
        if (msgs[i].role === 'assistant') {
          lastAsstIdx = i;
          break;
        }
      }
      if (lastAsstIdx > 0) {
        const prompt = msgs
          .slice(0, lastAsstIdx)
          .map((m) => m.content)
          .join('\n')
          .trim();
        const target = msgs[lastAsstIdx].content;
        if (prompt && target) pairs.push({ prompt, target });
      }
    }
    return;
  }

  // { prompt, target|completion|response }
  const prompt = str('prompt') ?? str('question');
  const target =
    str('target') ?? str('completion') ?? str('response') ?? str('answer');
  if (prompt !== undefined && target !== undefined) {
    pairs.push({ prompt, target });
    rawTexts.push(`${prompt}${target}`);
    return;
  }

  // { instruction, input?, output }
  const instruction = str('instruction');
  const output = str('output');
  const input = str('input');
  if (instruction !== undefined && output !== undefined) {
    const fullPrompt =
      input && input.trim().length > 0 ? `${instruction}\n${input}` : instruction;
    pairs.push({ prompt: fullPrompt, target: output });
    rawTexts.push(`${fullPrompt}\n${output}`);
    return;
  }

  // { input, output }
  if (input !== undefined && output !== undefined) {
    pairs.push({ prompt: input, target: output });
    rawTexts.push(`${input}${output}`);
    return;
  }

  // { text }
  const text = str('text') ?? str('content');
  if (text !== undefined && text.trim().length > 0) {
    rawTexts.push(text);
  }
}

const PROMPT_HEADERS = new Set(['prompt', 'input', 'instruction', 'question']);
const TARGET_HEADERS = new Set([
  'target',
  'output',
  'response',
  'completion',
  'answer',
]);

export function parseDatasetText(
  raw: string,
  filename?: string,
): { pairs: LoRATrainPair[]; rawTexts: string[]; format: 'jsonl' | 'csv' | 'txt' } {
  const trimmed = raw.trim();
  const ext = filename?.toLowerCase().split('.').pop();

  let format: 'jsonl' | 'csv' | 'txt';
  if (ext === 'jsonl' || ext === 'ndjson' || ext === 'json') {
    format = 'jsonl';
  } else if (ext === 'csv') {
    format = 'csv';
  } else if (ext === 'txt') {
    format = 'txt';
  } else {
    const firstLine = trimmed.split(/\r?\n/, 1)[0]?.trim() ?? '';
    if (firstLine.startsWith('{') || firstLine.startsWith('[')) {
      format = 'jsonl';
    } else if (firstLine.includes(',')) {
      const cols = firstLine
        .split(',')
        .map((c) => c.trim().replace(/^"|"$/g, '').toLowerCase());
      const hasKnownHeader = cols.some(
        (c) => PROMPT_HEADERS.has(c) || TARGET_HEADERS.has(c) || c === 'text',
      );
      format = hasKnownHeader ? 'csv' : 'txt';
    } else {
      format = 'txt';
    }
  }

  const pairs: LoRATrainPair[] = [];
  const rawTexts: string[] = [];

  if (!trimmed) {
    return { pairs, rawTexts, format };
  }

  if (format === 'jsonl') {
    if (trimmed.startsWith('[')) {
      const arr = JSON.parse(trimmed) as unknown;
      if (Array.isArray(arr)) {
        for (const item of arr) {
          if (item && typeof item === 'object') {
            extractRecordPair(item as Record<string, unknown>, pairs, rawTexts);
          }
        }
      }
    } else {
      for (const line of trimmed.split(/\r?\n/)) {
        const s = line.trim();
        if (!s) continue;
        try {
          const parsed = JSON.parse(s) as unknown;
          if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
            extractRecordPair(parsed as Record<string, unknown>, pairs, rawTexts);
          }
        } catch {
          // Skip malformed lines in user-uploaded JSONL
        }
      }
    }
    return { pairs, rawTexts, format };
  }

  if (format === 'csv') {
    const rows = parseCsvRows(trimmed);
    if (rows.length === 0) return { pairs, rawTexts, format };

    const header = rows[0].map((c) => c.trim().toLowerCase());
    const pIdx = header.findIndex((h) => PROMPT_HEADERS.has(h));
    const tIdx = header.findIndex((h) => TARGET_HEADERS.has(h));
    const textIdx = header.findIndex((h) => h === 'text' || h === 'content');

    if (pIdx >= 0 && tIdx >= 0) {
      for (let r = 1; r < rows.length; r++) {
        const prompt = rows[r][pIdx] ?? '';
        const target = rows[r][tIdx] ?? '';
        if (prompt || target) {
          pairs.push({ prompt, target });
          rawTexts.push(`${prompt}${target}`);
        }
      }
    } else if (textIdx >= 0) {
      for (let r = 1; r < rows.length; r++) {
        const t = rows[r][textIdx] ?? '';
        if (t.trim()) rawTexts.push(t);
      }
    } else if (rows[0].length >= 2) {
      for (const row of rows) {
        const prompt = row[0] ?? '';
        const target = row[1] ?? '';
        if (prompt || target) {
          pairs.push({ prompt, target });
          rawTexts.push(`${prompt}${target}`);
        }
      }
    } else {
      for (const row of rows) {
        if (row[0]?.trim()) rawTexts.push(row[0]);
      }
    }
    return { pairs, rawTexts, format };
  }

  // Plain .txt: split on blank lines into passages
  const blocks = trimmed
    .split(/\r?\n\s*\r?\n/)
    .map((b) => b.trim())
    .filter((b) => b.length > 0);
  rawTexts.push(...(blocks.length > 0 ? blocks : [trimmed]));
  return { pairs, rawTexts, format };
}

function softmaxTokenStats(
  logits: Float32Array,
  targetId: number,
): { prob: number; nll: number; topAltId: number; topAltProb: number; rank: number } {
  const n = logits.length;
  let maxLogit = -Infinity;
  for (let i = 0; i < n; i++) {
    if (logits[i] > maxLogit) maxLogit = logits[i];
  }
  let sumExp = 0;
  for (let i = 0; i < n; i++) {
    sumExp += Math.exp(logits[i] - maxLogit);
  }
  const invSum = 1 / Math.max(sumExp, 1e-30);
  const targetVal = logits[targetId];
  const prob = Math.exp(targetVal - maxLogit) * invSum;
  const nll = -Math.log(Math.max(prob, 1e-12));

  let rank = 0;
  let topAltId = targetId;
  let topAltVal = -Infinity;
  for (let i = 0; i < n; i++) {
    if (logits[i] > targetVal) rank++;
    if (i !== targetId && logits[i] > topAltVal) {
      topAltVal = logits[i];
      topAltId = i;
    }
  }
  const topAltProb =
    topAltVal > -Infinity ? Math.exp(topAltVal - maxLogit) * invSum : prob;

  return { prob, nll, topAltId, topAltProb, rank };
}

/**
 * Computes per-token surprise (NLL, probability, top alternative, rank),
 * mean NLL, perplexity, and bits-per-byte for a piece of text.
 */
export async function computeSurpriseHeatmap(
  model: DatasetModelLike,
  text: string,
  options: {
    maxTokens?: number;
    channels?: SteeringChannel[];
    surgery?: SurgeryConfig;
  } = {},
): Promise<SurpriseReport> {
  const maxLen = Math.min(
    options.maxTokens ?? 256,
    model.maxSeqLen ?? model.config.contextLength,
  );
  const tokenIds = model.tokenizer.encode(text, false).slice(0, maxLen);
  if (tokenIds.length < 2) {
    return { tokens: [], meanNll: 0, perplexity: 1, bitsPerByte: 0 };
  }

  model.resetKV();
  const tokens: SurpriseToken[] = [];
  let sumNll = 0;

  for (let i = 0; i < tokenIds.length - 1; i++) {
    const res = await model.forwardToken(tokenIds[i], i, options.channels, {
      surgery: options.surgery,
    });
    const nextId = tokenIds[i + 1];
    const { prob, nll, topAltId, topAltProb, rank } = softmaxTokenStats(
      res.logits,
      nextId,
    );
    sumNll += nll;
    tokens.push({
      tokenId: nextId,
      text: model.tokenizer.decodeTokenDisplay(nextId),
      nll,
      prob,
      topAlt: model.tokenizer.decodeTokenDisplay(topAltId),
      topAltProb,
      rank,
    });
  }

  const meanNll = sumNll / tokens.length;
  const perplexity = Math.exp(meanNll);
  const scoredText = model.tokenizer.decode(tokenIds.slice(1), false);
  const totalBytes = Math.max(1, utf8Encoder.encode(scoredText).byteLength);
  const bitsPerByte = sumNll / Math.LN2 / totalBytes;

  return { tokens, meanNll, perplexity, bitsPerByte };
}

async function computePairTargetNll(
  model: DatasetModelLike,
  pair: LoRATrainPair,
  channels?: SteeringChannel[],
  surgery?: SurgeryConfig,
  useChatFormat = false,
): Promise<number> {
  const promptText = useChatFormat
    ? model.tokenizer.formatChat([{ role: 'user', content: pair.prompt }], true)
    : pair.prompt;
  const promptIds = model.tokenizer.encode(promptText, false);
  const targetIds = model.tokenizer.encode(pair.target, false);
  if (promptIds.length === 0 || targetIds.length === 0) return 0;

  const maxLen = model.maxSeqLen ?? model.config.contextLength;
  const fullIds = [...promptIds, ...targetIds].slice(0, maxLen);
  const targetStartPos = promptIds.length - 1;
  if (targetStartPos >= fullIds.length - 1) return 0;

  model.resetKV();
  let sumNll = 0;
  let count = 0;

  for (let i = 0; i < fullIds.length - 1; i++) {
    const res = await model.forwardToken(fullIds[i], i, channels, { surgery });
    if (i >= targetStartPos) {
      const { nll } = softmaxTokenStats(res.logits, fullIds[i + 1]);
      sumNll += nll;
      count++;
    }
  }
  return count > 0 ? sumNll / count : 0;
}

/**
 * Evaluates baseline (untouched) vs sculpted+surgery model on target completion NLL & PPL.
 */
export async function evaluateDatasetPairs(
  model: DatasetModelLike,
  pairs: LoRATrainPair[],
  options: {
    channels?: SteeringChannel[];
    surgery?: SurgeryConfig;
    maxItems?: number;
    useChatFormat?: boolean;
    onProgress?: (completed: number, total: number) => void;
  } = {},
): Promise<EvalReport> {
  const selected =
    options.maxItems !== undefined ? pairs.slice(0, options.maxItems) : pairs;
  const items: EvalItemResult[] = [];
  let sumBasePpl = 0;
  let sumSculptedPpl = 0;
  let wins = 0;

  for (let idx = 0; idx < selected.length; idx++) {
    const pair = selected[idx];
    const baseNll = await computePairTargetNll(
      model,
      pair,
      undefined,
      undefined,
      options.useChatFormat,
    );
    const sculptedNll = await computePairTargetNll(
      model,
      pair,
      options.channels,
      options.surgery,
      options.useChatFormat,
    );
    const basePpl = Math.exp(baseNll);
    const sculptedPpl = Math.exp(sculptedNll);
    const improved = sculptedNll < baseNll - 1e-6;
    if (improved) wins++;
    sumBasePpl += basePpl;
    sumSculptedPpl += sculptedPpl;

    items.push({
      prompt: pair.prompt,
      target: pair.target,
      baseNll,
      sculptedNll,
      basePpl,
      sculptedPpl,
      improved,
    });
    options.onProgress?.(idx + 1, selected.length);
  }

  const n = items.length;
  const baseMeanPpl = n > 0 ? sumBasePpl / n : 1;
  const sculptedMeanPpl = n > 0 ? sumSculptedPpl / n : 1;
  return {
    items,
    baseMeanPpl,
    sculptedMeanPpl,
    deltaPpl: sculptedMeanPpl - baseMeanPpl,
    winRate: n > 0 ? wins / n : 0,
  };
}
