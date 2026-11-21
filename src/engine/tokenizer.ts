import type { ChatMessage, GGUFMetadataValue } from './types.ts';

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder('utf-8', { fatal: false });

// Exact GPT-2 byte <-> unicode mapping used by Qwen2/2.5, SmolLM2, Llama-3.
const BYTE_TO_UNICODE: string[] = new Array(256);
const UNICODE_TO_BYTE = new Map<string, number>();

(function initByteUnicodeMaps() {
  const bs: number[] = [];
  for (let b = 33; b <= 126; b++) bs.push(b);
  for (let b = 161; b <= 172; b++) bs.push(b);
  for (let b = 174; b <= 255; b++) bs.push(b);
  const cs = [...bs];
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  for (let i = 0; i < bs.length; i++) {
    const ch = String.fromCharCode(cs[i]);
    BYTE_TO_UNICODE[bs[i]] = ch;
    UNICODE_TO_BYTE.set(ch, bs[i]);
  }
})();

// Pre-tokenizer regex covering GPT-2 / Qwen2 / Llama-3 contractions, words, digits, punctuation, whitespace.
const GPT2_SPLIT_RE =
  /(?:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;

export interface StreamDecoder {
  push(tokenId: number): string;
  flush(): string;
  reset(): void;
}

export class Tokenizer {
  public readonly tokens: string[];
  public readonly scores: Float32Array;
  public readonly tokenTypes: Uint8Array;
  public readonly modelType: 'gpt2' | 'llama';
  public readonly bosTokenId: number;
  public readonly eosTokenId: number;
  public readonly addBosToken: boolean;
  public readonly chatTemplate?: string;
  public readonly stopTokenIds: Set<number>;

  private readonly tokenToId = new Map<string, number>();
  private readonly mergeRanks = new Map<string, number>();
  private readonly specialTokens: string[] = [];
  private readonly specialTokenIds = new Set<number>();
  private readonly specialRegex: RegExp | null;
  private readonly bpeCache = new Map<string, string[]>();

  constructor(metadata: Record<string, GGUFMetadataValue>) {
    const rawTokens = metadata['tokenizer.ggml.tokens'];
    if (!Array.isArray(rawTokens) || rawTokens.length === 0) {
      throw new Error('GGUF metadata missing tokenizer.ggml.tokens');
    }
    this.tokens = rawTokens.map((t) => String(t));

    const rawScores = metadata['tokenizer.ggml.scores'];
    this.scores = new Float32Array(this.tokens.length);
    if (Array.isArray(rawScores)) {
      for (let i = 0; i < Math.min(rawScores.length, this.tokens.length); i++) {
        this.scores[i] = Number(rawScores[i]);
      }
    }

    const rawTypes = metadata['tokenizer.ggml.token_type'];
    this.tokenTypes = new Uint8Array(this.tokens.length);
    if (Array.isArray(rawTypes)) {
      for (let i = 0; i < Math.min(rawTypes.length, this.tokens.length); i++) {
        this.tokenTypes[i] = Number(rawTypes[i]);
      }
    } else {
      this.tokenTypes.fill(1);
    }

    const rawMerges = metadata['tokenizer.ggml.merges'];
    if (Array.isArray(rawMerges)) {
      for (let i = 0; i < rawMerges.length; i++) {
        this.mergeRanks.set(String(rawMerges[i]), i);
      }
    }

    const modelStr = String(metadata['tokenizer.ggml.model'] ?? '');
    this.modelType =
      modelStr === 'gpt2' || this.mergeRanks.size > 0 ? 'gpt2' : 'llama';

    this.bosTokenId = Number(metadata['tokenizer.ggml.bos_token_id'] ?? 1);
    this.eosTokenId = Number(metadata['tokenizer.ggml.eos_token_id'] ?? 2);
    this.addBosToken = Boolean(
      metadata['tokenizer.ggml.add_bos_token'] ??
        (this.modelType === 'llama' && this.bosTokenId >= 0),
    );
    this.chatTemplate =
      typeof metadata['tokenizer.chat_template'] === 'string'
        ? metadata['tokenizer.chat_template']
        : undefined;

    for (let i = 0; i < this.tokens.length; i++) {
      const tok = this.tokens[i];
      this.tokenToId.set(tok, i);
      const tType = this.tokenTypes[i];
      if (
        tType === 3 ||
        tType === 4 ||
        (tok.startsWith('<|') && tok.endsWith('|>')) ||
        tok === '<s>' ||
        tok === '</s>'
      ) {
        this.specialTokens.push(tok);
        this.specialTokenIds.add(i);
      }
    }

    // Match longest special tokens first.
    this.specialTokens.sort((a, b) => b.length - a.length);
    if (this.specialTokens.length > 0) {
      const escaped = this.specialTokens.map((s) =>
        s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'),
      );
      this.specialRegex = new RegExp(`(${escaped.join('|')})`, 'g');
    } else {
      this.specialRegex = null;
    }

    this.stopTokenIds = new Set<number>();
    if (this.eosTokenId >= 0 && this.eosTokenId < this.tokens.length) {
      this.stopTokenIds.add(this.eosTokenId);
    }
    for (const stopName of [
      '<|im_end|>',
      '<|eot_id|>',
      '<|endoftext|>',
      '</s>',
    ]) {
      const id = this.tokenToId.get(stopName);
      if (id !== undefined) this.stopTokenIds.add(id);
    }
  }

  get vocabSize(): number {
    return this.tokens.length;
  }

  tokenId(text: string): number | undefined {
    return this.tokenToId.get(text);
  }

  isSpecialToken(id: number): boolean {
    return this.specialTokenIds.has(id);
  }

  encode(text: string, addBos = false): number[] {
    const ids: number[] = [];
    if (addBos && this.bosTokenId >= 0 && this.bosTokenId < this.tokens.length) {
      ids.push(this.bosTokenId);
    }
    if (text.length === 0) return ids;

    if (!this.specialRegex) {
      this.encodePlain(text, ids);
      return ids;
    }

    const parts = text.split(this.specialRegex);
    for (const part of parts) {
      if (!part) continue;
      const specialId = this.tokenToId.get(part);
      if (specialId !== undefined && this.specialTokenIds.has(specialId)) {
        ids.push(specialId);
      } else {
        this.encodePlain(part, ids);
      }
    }
    return ids;
  }

  private encodePlain(text: string, out: number[]): void {
    if (this.modelType === 'gpt2') {
      this.encodeGPT2(text, out);
    } else {
      this.encodeSentencePiece(text, out);
    }
  }

  private encodeGPT2(text: string, out: number[]): void {
    const matches = text.match(GPT2_SPLIT_RE);
    if (!matches) return;

    for (const chunk of matches) {
      const rawBytes = textEncoder.encode(chunk);
      let mapped = '';
      for (let i = 0; i < rawBytes.length; i++) {
        mapped += BYTE_TO_UNICODE[rawBytes[i]];
      }

      const pieces = this.bpe(mapped);
      for (const piece of pieces) {
        const id = this.tokenToId.get(piece);
        if (id !== undefined) {
          out.push(id);
        } else {
          // Byte-level fallback if individual piece is missing from vocab.
          for (const ch of piece) {
            const cid = this.tokenToId.get(ch);
            if (cid !== undefined) out.push(cid);
          }
        }
      }
    }
  }

  private bpe(token: string): string[] {
    const cached = this.bpeCache.get(token);
    if (cached) return cached;

    let word = Array.from(token);
    if (word.length <= 1) return word;

    while (word.length > 1) {
      let bestRank = Infinity;
      let bestIdx = -1;
      for (let i = 0; i < word.length - 1; i++) {
        const rank = this.mergeRanks.get(`${word[i]} ${word[i + 1]}`);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestIdx = i;
        }
      }
      if (bestIdx === -1) break;

      const merged = word[bestIdx] + word[bestIdx + 1];
      const next: string[] = [];
      let i = 0;
      while (i < word.length) {
        if (i < word.length - 1 && word[i] === word[bestIdx] && word[i + 1] === word[bestIdx + 1]) {
          next.push(merged);
          i += 2;
        } else {
          next.push(word[i]);
          i += 1;
        }
      }
      word = next;
    }

    if (this.bpeCache.size < 32768) {
      this.bpeCache.set(token, word);
    }
    return word;
  }

  private encodeSentencePiece(text: string, out: number[]): void {
    const normalized = '\u2581' + text.replace(/ /g, '\u2581');
    const symbols = Array.from(normalized);

    // Score-guided adjacent merge loop (standard llama.cpp SentencePiece BPE).
    while (symbols.length > 1) {
      let bestScore = -Infinity;
      let bestIdx = -1;
      for (let i = 0; i < symbols.length - 1; i++) {
        const cand = symbols[i] + symbols[i + 1];
        const id = this.tokenToId.get(cand);
        if (id !== undefined) {
          const score = this.scores[id];
          if (score > bestScore) {
            bestScore = score;
            bestIdx = i;
          }
        }
      }
      if (bestIdx === -1) break;
      symbols[bestIdx] = symbols[bestIdx] + symbols[bestIdx + 1];
      symbols.splice(bestIdx + 1, 1);
    }

    for (const sym of symbols) {
      const id = this.tokenToId.get(sym);
      if (id !== undefined) {
        out.push(id);
      } else {
        const bytes = textEncoder.encode(sym);
        for (const b of bytes) {
          const hexTok = `<0x${b.toString(16).toUpperCase().padStart(2, '0')}>`;
          const bid = this.tokenToId.get(hexTok);
          if (bid !== undefined) out.push(bid);
        }
      }
    }
  }

  private tokenToBytes(
    id: number,
    skipSpecial: boolean,
    preserveThinkTags = false,
  ): Uint8Array {
    if (id < 0 || id >= this.tokens.length) return new Uint8Array(0);
    const tok = this.tokens[id];
    if (preserveThinkTags && (tok === '<think>' || tok === '</think>')) {
      return textEncoder.encode(tok);
    }
    if (skipSpecial && this.specialTokenIds.has(id)) return new Uint8Array(0);

    if (this.specialTokenIds.has(id)) {
      return textEncoder.encode(tok);
    }

    if (this.modelType === 'gpt2') {
      const bytes: number[] = [];
      for (const ch of tok) {
        const b = UNICODE_TO_BYTE.get(ch);
        if (b !== undefined) {
          bytes.push(b);
        } else {
          for (const ub of textEncoder.encode(ch)) bytes.push(ub);
        }
      }
      return new Uint8Array(bytes);
    }

    // SentencePiece <0xXX> byte token
    const hexMatch = /^<0x([0-9A-Fa-f]{2})>$/.exec(tok);
    if (hexMatch) {
      return new Uint8Array([parseInt(hexMatch[1], 16)]);
    }
    return textEncoder.encode(tok.replace(/\u2581/g, ' '));
  }

  decode(ids: number[], skipSpecial = true): string {
    const chunks: Uint8Array[] = [];
    let total = 0;
    for (const id of ids) {
      const b = this.tokenToBytes(id, skipSpecial);
      if (b.length > 0) {
        chunks.push(b);
        total += b.length;
      }
    }
    const merged = new Uint8Array(total);
    let offset = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      offset += c.length;
    }
    let text = textDecoder.decode(merged);
    if (this.modelType === 'llama' && text.startsWith(' ')) {
      text = text.slice(1);
    }
    return text;
  }

  decodeTokenDisplay(id: number): string {
    if (id < 0 || id >= this.tokens.length) return '';
    if (this.specialTokenIds.has(id)) return this.tokens[id];
    const b = this.tokenToBytes(id, false);
    return textDecoder.decode(b);
  }

  createStreamDecoder(
    skipSpecial = true,
    preserveThinkTags = false,
  ): StreamDecoder {
    let decoder = new TextDecoder('utf-8', { fatal: false });
    let started = false;
    return {
      push: (tokenId: number): string => {
        const bytes = this.tokenToBytes(
          tokenId,
          skipSpecial,
          preserveThinkTags,
        );
        if (bytes.length === 0) return '';
        let piece = decoder.decode(bytes, { stream: true });
        if (!started && this.modelType === 'llama' && piece.startsWith(' ')) {
          piece = piece.slice(1);
        }
        if (piece.length > 0) started = true;
        return piece;
      },
      flush: (): string => {
        const rest = decoder.decode(new Uint8Array(0), { stream: false });
        decoder = new TextDecoder('utf-8', { fatal: false });
        started = false;
        return rest;
      },
      reset: (): void => {
        decoder = new TextDecoder('utf-8', { fatal: false });
        started = false;
      },
    };
  }

  get supportsThinking(): boolean {
    return (
      this.tokenToId.has('<think>') &&
      this.tokenToId.has('</think>') &&
      Boolean(this.chatTemplate?.includes('</think>'))
    );
  }

  detectChatFormat(): 'chatml' | 'llama3' | 'plain' {
    if (
      this.tokenToId.has('<|im_start|>') &&
      this.tokenToId.has('<|im_end|>')
    ) {
      return 'chatml';
    }
    if (
      this.tokenToId.has('<|start_header_id|>') &&
      this.tokenToId.has('<|eot_id|>')
    ) {
      return 'llama3';
    }
    if (this.chatTemplate?.includes('<|im_start|>')) return 'chatml';
    if (this.chatTemplate?.includes('<|start_header_id|>')) return 'llama3';
    return 'plain';
  }

  formatChat(
    messages: ChatMessage[],
    addGenerationPrompt = true,
    options?: { enableThinking?: boolean },
  ): string {
    const fmt = this.detectChatFormat();
    if (fmt === 'chatml') {
      let out = '';
      for (const m of messages) {
        out += `<|im_start|>${m.role}\n${m.content}<|im_end|>\n`;
      }
      if (addGenerationPrompt) {
        out += '<|im_start|>assistant\n';
        // Hybrid-thinking ChatML models (Qwen3, SmolLM3) emit empty <think> block unless thinking is enabled.
        if (this.supportsThinking && !options?.enableThinking) {
          out += '<think>\n\n</think>\n\n';
        }
      }
      return out;
    }

    if (fmt === 'llama3') {
      let out = this.tokenToId.has('<|begin_of_text|>')
        ? '<|begin_of_text|>'
        : '';
      for (const m of messages) {
        out += `<|start_header_id|>${m.role}<|end_header_id|>\n\n${m.content}<|eot_id|>`;
      }
      if (addGenerationPrompt) {
        out += '<|start_header_id|>assistant<|end_header_id|>\n\n';
      }
      return out;
    }

    let out = '';
    for (const m of messages) {
      out += `${m.role}: ${m.content}\n`;
    }
    if (addGenerationPrompt) {
      out += 'assistant:';
    }
    return out;
  }
}
