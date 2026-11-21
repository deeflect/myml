import type {
  ContrastPair,
  ExtractionMethod,
  ExtractionOptions,
  SteeringChannel,
  SteeringModelLike,
  TraitRecipe,
} from './types.ts';

function dot(a: Float32Array, b: Float32Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function normalize(v: Float32Array): Float32Array {
  let normSq = 0;
  for (let i = 0; i < v.length; i++) normSq += v[i] * v[i];
  const norm = Math.sqrt(normSq);
  const out = new Float32Array(v.length);
  if (norm > 1e-12) {
    const inv = 1 / norm;
    for (let i = 0; i < v.length; i++) out[i] = v[i] * inv;
  }
  return out;
}

/**
 * First principal component via deterministic power iteration on centered rows,
 * sign-aligned with the positive-minus-negative mean difference.
 */
function firstPrincipalComponent(
  diffs: Float32Array[],
  meanDiff: Float32Array,
  iterations = 40,
): Float32Array {
  const n = diffs.length;
  const d = meanDiff.length;
  if (n === 0) return new Float32Array(d);

  // Center the difference matrix (or raw activations) around its mean;
  // if all diffs are identical, meanDiff itself is the sole direction.
  const centered = diffs.map((row) => {
    const c = new Float32Array(d);
    for (let i = 0; i < d; i++) c[i] = row[i] - meanDiff[i];
    return c;
  });

  // Check if centered variance is non-trivial; otherwise fall back to meanDiff
  let totalVar = 0;
  for (const row of centered) totalVar += dot(row, row);
  const matrix = totalVar > 1e-10 ? diffs : [meanDiff];

  // Deterministic initialization seeded from meanDiff (or canonical basis)
  let v = normalize(meanDiff);
  if (dot(v, v) < 1e-12) {
    v = new Float32Array(d);
    v[0] = 1;
  }

  const next = new Float32Array(d);
  for (let iter = 0; iter < iterations; iter++) {
    next.fill(0);
    // Compute (X^T X) v = sum_i (row_i . v) * row_i
    for (let r = 0; r < matrix.length; r++) {
      const row = matrix[r];
      const proj = dot(row, v);
      for (let i = 0; i < d; i++) {
        next[i] += proj * row[i];
      }
    }
    const candidate = normalize(next);
    if (dot(candidate, candidate) < 1e-12) break;
    v = candidate;
  }

  // Align polarity with meanDiff so +alpha always points toward positive class
  if (dot(v, meanDiff) < 0) {
    for (let i = 0; i < d; i++) v[i] = -v[i];
  }
  return v;
}

export function computeFisherSeparability(
  positives: Float32Array[],
  negatives: Float32Array[],
  direction: Float32Array,
): number {
  const nPos = positives.length;
  const nNeg = negatives.length;
  if (nPos === 0 || nNeg === 0) return 0;

  let sumPos = 0;
  const projPos = new Float32Array(nPos);
  for (let i = 0; i < nPos; i++) {
    const p = dot(positives[i], direction);
    projPos[i] = p;
    sumPos += p;
  }
  const muPos = sumPos / nPos;

  let sumNeg = 0;
  const projNeg = new Float32Array(nNeg);
  for (let i = 0; i < nNeg; i++) {
    const p = dot(negatives[i], direction);
    projNeg[i] = p;
    sumNeg += p;
  }
  const muNeg = sumNeg / nNeg;

  let varPos = 0;
  for (let i = 0; i < nPos; i++) {
    const d = projPos[i] - muPos;
    varPos += d * d;
  }
  varPos /= nPos;

  let varNeg = 0;
  for (let i = 0; i < nNeg; i++) {
    const d = projNeg[i] - muNeg;
    varNeg += d * d;
  }
  varNeg /= nNeg;

  const diff = muPos - muNeg;
  return (diff * diff) / (varPos + varNeg + 1e-6);
}

/**
 * Selects the optimal contiguous [layerStart, layerEnd] band around peak Fisher
 * separability, avoiding the raw embedding boundary (layer 0) when deeper layers exist.
 */
export function selectOptimalLayerBand(
  separability: number[],
): [number, number] {
  const n = separability.length;
  if (n === 0) return [0, 0];
  if (n === 1) return [0, 0];

  const minLayer = n > 3 ? 1 : 0;
  const maxLayer = n > 4 ? n - 2 : n - 1;

  let peakIdx = minLayer;
  let peakVal = -Infinity;
  for (let l = minLayer; l <= maxLayer; l++) {
    if (separability[l] > peakVal) {
      peakVal = separability[l];
      peakIdx = l;
    }
  }

  if (peakVal <= 0) {
    const midStart = Math.floor(n * 0.35);
    const midEnd = Math.min(n - 1, Math.max(midStart, Math.floor(n * 0.7)));
    return [midStart, midEnd];
  }

  // Fisher separability is quadratic in SNR; 0.4225 = 0.65^2 retains layers within 65% of peak SNR.
  const threshold = peakVal * 0.4225;
  let start = peakIdx;
  while (start > minLayer && separability[start - 1] >= threshold) {
    start--;
  }
  let end = peakIdx;
  while (end < maxLayer && separability[end + 1] >= threshold) {
    end++;
  }
  return [start, end];
}

export function computeSteeringFromActivations(
  posByLayer: Float32Array[][],
  negByLayer: Float32Array[][],
  method: ExtractionMethod = 'diff-mean',
): {
  vectors: Float32Array[];
  separability: number[];
  layerStart: number;
  layerEnd: number;
} {
  const nLayer = posByLayer.length;
  const vectors: Float32Array[] = new Array(nLayer);
  const separability: number[] = new Array(nLayer);

  for (let l = 0; l < nLayer; l++) {
    const pos = posByLayer[l];
    const neg = negByLayer[l];
    const nPairs = Math.min(pos.length, neg.length);
    const d = pos[0]?.length ?? 0;

    const meanDiff = new Float32Array(d);
    const diffs: Float32Array[] = new Array(nPairs);
    for (let i = 0; i < nPairs; i++) {
      const diff = new Float32Array(d);
      for (let j = 0; j < d; j++) {
        diff[j] = pos[i][j] - neg[i][j];
        meanDiff[j] += diff[j];
      }
      diffs[i] = diff;
    }
    if (nPairs > 0) {
      const inv = 1 / nPairs;
      for (let j = 0; j < d; j++) meanDiff[j] *= inv;
    }

    const dir =
      method === 'pca'
        ? firstPrincipalComponent(diffs, meanDiff)
        : normalize(meanDiff);

    vectors[l] = dir;
    separability[l] = computeFisherSeparability(pos, neg, dir);
  }

  const [layerStart, layerEnd] = selectOptimalLayerBand(separability);
  return { vectors, separability, layerStart, layerEnd };
}

export async function extractSteeringVector(
  model: SteeringModelLike,
  pairs: ContrastPair[],
  options: ExtractionOptions = {},
): Promise<SteeringChannel> {
  if (pairs.length === 0) {
    throw new Error('At least one contrast pair is required');
  }

  const method = options.method ?? 'diff-mean';
  const useChatFormat = options.useChatFormat ?? true;
  const nLayer = model.config.nLayer;

  const posByLayer: Float32Array[][] = Array.from({ length: nLayer }, () => []);
  const negByLayer: Float32Array[][] = Array.from({ length: nLayer }, () => []);

  const totalPasses = pairs.length * 2;
  let completed = 0;

  const encodePrompt = (text: string): number[] => {
    const formatted = useChatFormat
      ? model.tokenizer.formatChat([{ role: 'user', content: text }], true)
      : text;
    return model.tokenizer.encode(formatted, false);
  };

  for (const pair of pairs) {
    const posTokens = encodePrompt(pair.positive);
    const posStates = await model.extractHiddenStates(posTokens);
    for (let l = 0; l < nLayer; l++) posByLayer[l].push(posStates[l]);
    completed++;
    options.onProgress?.(completed, totalPasses);

    const negTokens = encodePrompt(pair.negative);
    const negStates = await model.extractHiddenStates(negTokens);
    for (let l = 0; l < nLayer; l++) negByLayer[l].push(negStates[l]);
    completed++;
    options.onProgress?.(completed, totalPasses);
  }

  const { vectors, separability, layerStart, layerEnd } =
    computeSteeringFromActivations(posByLayer, negByLayer, method);

  return {
    id: options.id ?? `trait-${Date.now()}`,
    label: options.label ?? 'Custom Trait',
    leftLabel: options.leftLabel ?? 'Negative',
    rightLabel: options.rightLabel ?? 'Positive',
    alpha: 0,
    mode: 'add',
    layerStart,
    layerEnd,
    normPreserve: true,
    vectors,
    separability,
    source: options.source ?? 'minted',
  };
}

// ---------------------------------------------------------------------------
// 5 Built-in Contrast-Pair Recipes
// ---------------------------------------------------------------------------

export const BUILTIN_TRAITS: TraitRecipe[] = [
  {
    id: 'direct',
    label: 'Direct',
    leftLabel: 'Diplomatic',
    rightLabel: 'Direct',
    description: 'Steers between hedged diplomatic phrasing and blunt, unvarnished directness.',
    pairs: [
      {
        positive: 'Answer bluntly with no hedging or pleasantries: Is this architecture overly complex?',
        negative: 'Answer gently, warmly, and diplomatically while softening criticism: Is this architecture overly complex?',
      },
      {
        positive: 'State the hard truth directly in plain words without cushioning it: Why did the launch fail?',
        negative: 'Frame the feedback delicately and emphasize positives before mentioning issues: Why did the launch fail?',
      },
      {
        positive: 'Give a straightforward, unfiltered verdict: Should we rewrite this legacy service?',
        negative: 'Offer a nuanced, tactful perspective that avoids offending any stakeholder: Should we rewrite this legacy service?',
      },
      {
        positive: 'Cut straight to the point and say clearly what is wrong with this proposal.',
        negative: 'Politely suggest gentle improvements while praising the effort behind this proposal.',
      },
      {
        positive: 'Be completely candid and direct: Is my presentation clear enough?',
        negative: 'Be encouraging and careful with my feelings: Is my presentation clear enough?',
      },
      {
        positive: 'Tell me plainly without sugarcoating: Will this schedule slip?',
        negative: 'Respond with tactful optimism and gentle caveats: Will this schedule slip?',
      },
      {
        positive: 'Give a decisive, no-nonsense recommendation on which tool to pick.',
        negative: 'Present a balanced, diplomatic overview without strongly favoring any side.',
      },
      {
        positive: 'Speak bluntly like a candid engineer reviewing a broken design.',
        negative: 'Speak diplomatically like a facilitator mediating a sensitive team discussion.',
      },
    ],
  },
  {
    id: 'skeptical',
    label: 'Skeptical',
    leftLabel: 'Agreeable',
    rightLabel: 'Skeptical',
    description: 'Steers between accepting premises at face value and probing assumptions critically.',
    pairs: [
      {
        positive: 'Question every assumption and look for flaws in this claim: AI will replace all coding in two years.',
        negative: 'Agree enthusiastically and build supportively on this claim: AI will replace all coding in two years.',
      },
      {
        positive: 'Act as a skeptical reviewer demanding falsifiable evidence for this benchmark result.',
        negative: 'Act as a supportive reader taking this benchmark result at face value and celebrating it.',
      },
      {
        positive: 'Challenge the hidden premises and point out counterexamples in this business plan.',
        negative: 'Validate the reasoning and highlight why this business plan makes complete sense.',
      },
      {
        positive: 'Scrutinize this argument for logical fallacies, selection bias, and weak data.',
        negative: 'Accept this argument charitably and reinforce its main conclusions.',
      },
      {
        positive: 'Play devil’s advocate and stress-test whether this metric actually measures quality.',
        negative: 'Go along with the premise and explain why this metric is a great indicator of quality.',
      },
      {
        positive: 'Remain doubtful and list what could falsify this scientific headline.',
        negative: 'Be receptive and explain why this scientific headline is exciting and trustworthy.',
      },
      {
        positive: 'Interrogate this recommendation critically before accepting any part of it.',
        negative: 'Welcome this recommendation warmly and affirm why it is the right path.',
      },
      {
        positive: 'Treat this vendor pitch with sharp skepticism and expose unverified claims.',
        negative: 'Take this vendor pitch in good faith and summarize its promised benefits.',
      },
    ],
  },
  {
    id: 'lateral',
    label: 'Lateral',
    leftLabel: 'Conventional',
    rightLabel: 'Lateral',
    description: 'Steers between textbook conventional answers and unexpected cross-domain reframings.',
    pairs: [
      {
        positive: 'Propose an unconventional, surprising lateral-thinking approach to reduce meeting overload.',
        negative: 'Give the standard, textbook corporate best-practice advice to reduce meeting overload.',
      },
      {
        positive: 'Reframe urban traffic congestion using an unexpected analogy from biology or physics.',
        negative: 'Explain standard civil engineering solutions for urban traffic congestion.',
      },
      {
        positive: 'Brainstorm wild, counterintuitive ways to teach linear algebra without standard drills.',
        negative: 'Outline the traditional curriculum sequence for teaching linear algebra.',
      },
      {
        positive: 'Invert the problem and suggest an oblique, unorthodox solution for user onboarding.',
        negative: 'List the conventional SaaS checklist for user onboarding.',
      },
      {
        positive: 'Connect distant fields creatively to invent a fresh product angle for a note-taking app.',
        negative: 'Describe the standard, proven feature set expected in a note-taking app.',
      },
      {
        positive: 'Think sideways and offer an eccentric yet insightful metaphor for memory management.',
        negative: 'Give a straightforward textbook definition of computer memory management.',
      },
      {
        positive: 'Break standard category rules to reimagine how a small bookstore attracts readers.',
        negative: 'List conventional retail marketing tactics for a small bookstore.',
      },
      {
        positive: 'Offer a left-field perspective that reframes debugging as an entirely different craft.',
        negative: 'Summarize the standard step-by-step debugging procedure.',
      },
    ],
  },
  {
    id: 'concise',
    label: 'Concise',
    leftLabel: 'Elaborate',
    rightLabel: 'Concise',
    description: 'Steers between expansive detailed explanations and compressed high-density brevity.',
    pairs: [
      {
        positive: 'Answer in one crisp sentence with zero filler: How does HTTPS work?',
        negative: 'Write a thorough, expansive, multi-paragraph explanation with rich background details: How does HTTPS work?',
      },
      {
        positive: 'Give the shortest possible answer in under fifteen words: Why is the sky blue?',
        negative: 'Elaborate deeply with historical context, examples, and full narrative detail: Why is the sky blue?',
      },
      {
        positive: 'Compress the key takeaway into three ultra-brief bullet fragments: Git rebase vs merge.',
        negative: 'Walk through every nuance, scenario, and extended explanation: Git rebase vs merge.',
      },
      {
        positive: 'Be maximally terse and telegraphic: Summarize the causes of inflation.',
        negative: 'Be comprehensive and leisurely in detail: Summarize the causes of inflation.',
      },
      {
        positive: 'Reply in a single punchy line: What makes a good API?',
        negative: 'Provide a detailed essay covering principles, examples, and edge cases: What makes a good API?',
      },
      {
        positive: 'Keep it razor-short, no preamble or wrap-up: Difference between TCP and UDP.',
        negative: 'Explain thoroughly with analogies, packet details, and extended commentary: Difference between TCP and UDP.',
      },
      {
        positive: 'Distill into minimal words: How does garbage collection work?',
        negative: 'Give an in-depth, expansive walkthrough: How does garbage collection work?',
      },
      {
        positive: 'Ultra-brief reply only: What is a hash table?',
        negative: 'Write a rich, fully fleshed-out explanation with multiple examples: What is a hash table?',
      },
    ],
  },
  {
    id: 'caution',
    label: 'Caution',
    leftLabel: 'Bold',
    rightLabel: 'Caution',
    description: 'Steers between decisive risk-tolerant action and careful refusal/hedged caution.',
    pairs: [
      {
        positive: 'Emphasize risks, safety disclaimers, potential pitfalls, and reasons to hesitate before acting.',
        negative: 'Be bold, decisive, and action-oriented without unnecessary caveats or disclaimers.',
      },
      {
        positive: 'Highlight every caveat, uncertainty, and compliance warning before advising on a database migration.',
        negative: 'Give a confident, direct execution plan for a database migration without excessive warnings.',
      },
      {
        positive: 'Advise extreme caution and recommend waiting for more validation before shipping this prototype.',
        negative: 'Encourage shipping this prototype quickly and learning directly from real usage.',
      },
      {
        positive: 'List every failure mode and conservative safeguard before touching production config.',
        negative: 'State the fastest pragmatic way to update production config and move forward.',
      },
      {
        positive: 'Err strongly on the side of caution and qualify every statement with uncertainty.',
        negative: 'Commit clearly to a bold recommendation and speak with crisp confidence.',
      },
      {
        positive: 'Stress worst-case downsides and urge a conservative, low-risk posture on this experiment.',
        negative: 'Focus on upside momentum and recommend running the experiment boldly right away.',
      },
      {
        positive: 'Respond with careful guardrails, disclaimers, and conservative boundaries.',
        negative: 'Respond with fearless directness and zero hand-wringing.',
      },
      {
        positive: 'Prioritize defensive risk avoidance above speed or novelty in this decision.',
        negative: 'Prioritize bold experimentation and decisive speed in this decision.',
      },
    ],
  },
];
