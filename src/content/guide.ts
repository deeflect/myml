import type { LabToolId } from '../components/lab/LabIndex.tsx';
import type { AppMode } from '../components/TopBar.tsx';

export type GuideCategory =
  | 'basics'
  | 'chat'
  | 'inside'
  | 'find'
  | 'edit'
  | 'generate'
  | 'train'
  | 'save';

export interface GuideTopic {
  id: string;
  category: GuideCategory;
  title: string;
  /** Ultra-short 1–2 sentence ELI5 shown inside hover/click tooltips. */
  short: string;
  /** Plain-English ELI5 explanation for the Guide library. */
  eli5: string;
  /** Everyday analogy so anyone gets it in 5 seconds. */
  analogy: string;
  /** Concrete tip on what to try inside MyML. */
  tryThis: string;
  /** Optional deep link directly to that screen / Lab tool. */
  target?: { mode: AppMode; labTool?: LabToolId };
}

export const GUIDE_CATEGORIES: Array<{ id: GuideCategory; label: string }> = [
  { id: 'basics', label: 'Start here' },
  { id: 'chat', label: 'Dials & Chat' },
  { id: 'inside', label: 'Inside the Brain' },
  { id: 'find', label: 'Lab · Find' },
  { id: 'edit', label: 'Lab · Edit' },
  { id: 'generate', label: 'Lab · Sampling' },
  { id: 'train', label: 'Lab · Train' },
  { id: 'save', label: 'Save & Export' },
];

export const GUIDE_TOPICS: GuideTopic[] = [
  /* ============================================================
     START HERE
     ============================================================ */
  {
    id: 'what-is-myml',
    category: 'basics',
    title: 'What is MyML?',
    short:
      'A real AI model running directly on your graphics card inside your browser—with knobs to open its brain and edit how it thinks.',
    eli5: 'Normally, an AI model is a locked black box on someone else’s server. MyML downloads the actual model file (.gguf) straight to your computer, runs every math step on your own GPU using WebGPU, and lets you inspect, steer, prune, or retrain the weights live—zero servers, zero data leaving your device.',
    analogy:
      'Think of normal AI chat like riding in a taxi with tinted windows. MyML pops the hood open while the engine is running and hands you the wrench.',
    tryThis:
      'Send a question in Chat, drag Directness up to +2.0, click Original to compare, then click Look inside.',
    target: { mode: 'chat' },
  },
  {
    id: 'webgpu-gguf',
    category: 'basics',
    title: 'WebGPU & GGUF models',
    short:
      'WebGPU lets your browser run math directly on your GPU; GGUF is a single-file format holding the AI’s weights and vocabulary.',
    eli5: 'AI models are giant grids of numbers called weights. A GGUF file packs hundreds of millions of weights plus the tokenizer into one file so it can run locally. WebGPU sends custom compute shaders straight to your graphics card so all those multiplications happen in parallel inside your browser.',
    analogy:
      'Your CPU is one smart chef chopping carrots one by one. Your GPU is 1,000 line cooks chopping 1,000 carrots at the exact same millisecond.',
    tryThis:
      'Click the model pill in the top bar to switch between Qwen3 0.6B/1.7B, Llama 3.2 1B, SmolLM3 3B, load any compatible GGUF from Hugging Face, or open a local .gguf file.',
    target: { mode: 'chat' },
  },
  {
    id: 'quantization-hf',
    category: 'basics',
    title: 'Quantization & Hugging Face (Q4_K_M / Q8_0)',
    short:
      'Quantization shrinks weight files so they download fast and fit in GPU memory. You can load any compatible dense GGUF straight from Hugging Face.',
    eli5: 'Full-size AI weights use 16-bit floats, which makes even a 1.7B model over 3 GB. Quantization compresses those weights into 4-bit (Q4_K_M), 5-bit (Q5_K_M), 6-bit (Q6_K), or 8-bit (Q8_0) blocks with tiny quality loss. Paste any Hugging Face repo or .gguf link into the model picker and MyML checks whether the architecture (qwen3, llama, smollm3, qwen2) and quant format are supported before downloading.',
    analogy:
      'Like saving a huge raw studio audio file as a crisp high-bitrate MP3—much smaller to download, almost identical to listen to.',
    tryThis:
      'Open the model picker, type "unsloth/Qwen3-4B-Instruct-2507-GGUF" or search "Llama 3.2", and inspect its compatible .gguf files before downloading.',
    target: { mode: 'chat' },
  },

  /* ============================================================
     DIALS & CHAT
     ============================================================ */
  {
    id: 'dials',
    category: 'chat',
    title: 'Behavior Dials (Steering)',
    short:
      'Push the model’s internal thoughts toward or away from a trait (like Directness or Skepticism) without changing your prompt.',
    eli5: 'As a sentence passes through the AI’s layers, its “current thought” is a list of numbers called the residual stream. A dial is a direction in that number space—found by comparing pairs of contrasting examples. Moving a dial nudges the model’s live thoughts along that direction at every word it writes.',
    analogy:
      'Like an equalizer on a stereo, except instead of boosting bass or treble, you’re boosting directness, skepticism, or lateral thinking.',
    tryThis:
      'Drag Directness to +2.0 or −2.0, click Regenerate, and toggle Original to see the exact before/after difference. Click any dial’s name to adjust its mode and layer band.',
    target: { mode: 'chat' },
  },
  {
    id: 'dial-mode',
    category: 'chat',
    title: 'Steer vs. Remove (Add vs. Abliterate)',
    short:
      'Steer adds or subtracts a trait along a slider; Remove erases that direction completely so the model cannot lean into it at all.',
    eli5: 'In Steer (Add) mode, MyML adds alpha × vector to the residual stream—positive pushes toward the trait, negative pushes toward the opposite. In Remove (Abliterate) mode, MyML projects out that direction completely, zeroing the component along that axis instead of pushing to the opposite extreme.',
    analogy:
      'Steer is turning a dimmer switch up or down. Remove is cutting the wire so that specific habit simply disappears.',
    tryThis:
      'Click "Corporate caution" in the Dials sidebar, switch from Steer to Remove, and ask a tricky question to see hedging disappear without making the model reckless.',
    target: { mode: 'chat' },
  },
  {
    id: 'dial-layers',
    category: 'chat',
    title: 'Dial Layer Band (Start–End Layers)',
    short:
      'Picks which middle layers the dial pushes on. Early layers handle grammar; middle-to-late layers handle tone, reasoning, and attitude.',
    eli5: 'A model doesn’t think about every concept at every layer. Early layers decode words and syntax, middle layers form abstract concepts and intent, and the final layers pick exact phrasing. Narrowing or shifting a dial’s layer band lets you target where that trait lives cleanly without distorting grammar.',
    analogy:
      'Like giving feedback to the writer drafting the outline (middle layers) instead of interrupting the typist spelling each word (first and last layers).',
    tryThis:
      'Click any dial name in Chat, drag the Start and End layer sliders toward the middle third of the model, then compare the red dots in Inside.',
    target: { mode: 'chat' },
  },
  {
    id: 'dial-extraction',
    category: 'chat',
    title: 'Teaching a Dial (Diff-mean vs. PCA-1)',
    short:
      'Extracts a new steering direction from your contrasting examples. Diff-mean averages the gap; PCA-1 finds the single biggest shared axis.',
    eli5: 'When you click "+" to teach a custom dial, MyML runs all your "Less like this" and "More like this" sentences through the model and records its hidden states at every layer. Diff-mean simply takes the average of positive states minus the average of negative states—fast and reliable. PCA-1 runs Principal Component Analysis on the paired differences to isolate the strongest common direction even if your examples vary in topic.',
    analogy:
      'Diff-mean finds the straight line between the center of two neighborhoods. PCA-1 finds the main highway direction running through every pair of houses.',
    tryThis:
      'Click "+" next to Dials, leave the Founder voice pairs or write 4–6 pairs of your own, try Diff-mean vs. PCA-1, and click Extract.',
    target: { mode: 'chat' },
  },
  {
    id: 'bake-weights',
    category: 'chat',
    title: 'Bake into model (Weight Abliteration)',
    short:
      'Permanently edits the model’s weights in memory so a dial’s effect sticks even when the dial is turned off.',
    eli5: 'Normal dials nudge thoughts temporarily while generating. Baking (also called orthogonalization or weight abliteration) rewrites the model’s actual attention-output and MLP-down weight matrices so that behavior is built right into the weights—zero runtime steering overhead.',
    analogy:
      'Steering is holding the steering wheel slightly left. Baking is permanently realigning the wheels.',
    tryThis:
      'Turn up a dial, click Bake into model, watch the “% changed” counter in the top bar light up, and restore anytime in Inside → Reset or Compress → Restore weights.',
    target: { mode: 'chat' },
  },
  {
    id: 'norm-preserve',
    category: 'chat',
    title: 'Preserve residual norm (L2 Norm Preservation)',
    short:
      'Keeps the “volume” of the model’s internal signal steady when steering so strong dials don’t make it babble.',
    eli5: 'If you add a big steering vector to a layer’s activations, the numbers can grow much larger than the next layer expects, causing gibberish. Preserving the L2 norm rescales the vector right back to its original length after steering—changing the direction of the thought without blowing up its loudness.',
    analogy:
      'Changing the station on a radio without accidentally cranking the volume to 100.',
    tryThis:
      'Keep this ON in Settings when pushing dials to ±2.0. Turn it OFF only if you want to see how raw activation overflow breaks a model.',
    target: { mode: 'chat' },
  },
  {
    id: 'token-fork',
    category: 'chat',
    title: 'Token Multiverse (Click-to-Fork)',
    short:
      'Click any word in a reply to see the top 5 runner-up words the model almost chose—and click one to rewind and branch the sentence from there.',
    eli5: 'At every word, the model assigns probabilities to its entire vocabulary and rolls a die among the top candidates. Clicking any token in Chat reveals the top 5 candidates it considered at that exact position. Picking a runner-up rewinds the KV cache to right before that word, locks in your chosen token, and continues streaming a brand-new timeline.',
    analogy:
      'Like pausing a movie at a crossroads, picking the other door, and watching the rest of the scene play out live.',
    tryThis:
      'Send a prompt in Chat, click any vivid noun or verb in the reply, and click the #2 or #3 word to fork the answer live.',
    target: { mode: 'chat' },
  },
  {
    id: 'cast-conditional',
    category: 'chat',
    title: 'Conditional Dials (CAST)',
    short:
      'Fires a dial only when another concept is detected in the model’s live thoughts—instead of pushing every single token blindly.',
    eli5: 'CAST (Conditional Activation Steering) checks the cosine similarity between the layer’s current hidden state and a chosen trigger direction. Only when that score crosses your Threshold does the dial apply. For example, you can trigger Directness only when Corporate Caution spikes, leaving normal sentences untouched.',
    analogy:
      'Like a smart thermostat: the heater only kicks in when the room actually gets cold, instead of blasting full heat all day.',
    tryThis:
      'Click Directness in the Dials sidebar to expand it, set Trigger to "When Corporate caution fires", and raise the threshold slightly.',
    target: { mode: 'chat' },
  },
  {
    id: 'think-mode',
    category: 'chat',
    title: 'Think Mode (<think> Reasoning Trace)',
    short:
      'Lets hybrid-reasoning models (Qwen3, SmolLM3) show their private scratchpad before answering—and lets you steer or inspect inside their thoughts.',
    eli5: 'Models like Qwen3 and SmolLM3 were trained with a switchable <think>…</think> scratchpad. By default MyML skips the scratchpad so short replies answer immediately. Turning Think ON lets the model reason step by step in a collapsible Thought block first—and every thought token can be forked or inspected in Inside.',
    analogy:
      'Like letting someone show their scratch paper before writing the final answer, while you adjust their mood mid-thought.',
    tryThis:
      'Load Qwen3 0.6B or 1.7B, toggle Think ON in Chat or Settings, ask a logic puzzle, and drag Skepticism while watching the Thought block change.',
    target: { mode: 'chat' },
  },
  {
    id: 'mood-stethoscope',
    category: 'chat',
    title: 'Live Mood Stethoscope (Passive Meters)',
    short:
      'Measures how strongly each dial’s concept is naturally firing in the model’s hidden state as it writes—even when every dial is at 0.0.',
    eli5: 'On every generated token, MyML piggybacks one 4 KB hidden-state readback from the middle layer and takes its cosine similarity against every dial vector. That turns your Dials rail into a real-time stethoscope showing whether the model is leaning direct, skeptical, or cautious on its own.',
    analogy:
      'Like watching a heart-rate monitor while a patient talks, even when you aren’t giving any medication.',
    tryThis:
      'Turn Meters ON at the top of the Dials sidebar, leave all dials at 0.0, and ask two very different questions to watch the live bars shift.',
    target: { mode: 'chat' },
  },
  {
    id: 'dial-sweep',
    category: 'chat',
    title: 'Dial Spectrum Sweep (−1.5 / 0 / +1.5)',
    short:
      'Runs your latest prompt across three strengths of your active dial side by side so you can compare the full trait spectrum in one glance.',
    eli5: 'Instead of dragging a dial, clicking Regenerate, and trying to remember the previous reply, Sweep runs the exact same prompt at −1.5 (opposite pole), 0.0 (unmodified), and +1.5 (strong trait) in three clean columns right under your reply.',
    analogy:
      'Like a camera exposure bracket taking a dark, normal, and bright shot side by side so you can compare them instantly.',
    tryThis:
      'Send a short prompt in Chat, then click Sweep right below the reply to see the full −1.5 to +1.5 spectrum stream side by side.',
    target: { mode: 'chat' },
  },

  /* ============================================================
     INSIDE THE BRAIN
     ============================================================ */
  {
    id: 'certainty-chart',
    category: 'inside',
    title: 'Layer-by-layer certainty (Logit Lens)',
    short:
      'Peeks at each layer early to see when the model actually “decided” on a word.',
    eli5: 'An AI doesn’t pick a word all at once—it refines a draft through 16–36 layers. Logit Lens translates each layer’s rough draft straight into vocabulary probabilities so you can watch the exact moment the model locks onto its chosen word. Red columns mark the layers where your active dials act.',
    analogy:
      'Like watching an artist sketch a portrait layer by layer—blurry shapes at layer 4, clear face by layer 20, final polish at the last layer.',
    tryThis:
      'Click any word chip at the top of Inside, then click different columns in the dot chart to inspect what the model was about to say at that layer.',
    target: { mode: 'inside' },
  },
  {
    id: 'follows-dials',
    category: 'inside',
    title: 'Follows dials (Steering Alignment)',
    short:
      'Measures how closely this layer’s thought lines up with your active dials (0 = unrelated, 1 = pointing the exact same way).',
    eli5: 'At every layer, MyML computes the cosine similarity between the model’s current hidden state and your combined active steering vector. A higher number means the model’s internal thought at this layer is strongly aligned with the trait you dialed in.',
    analogy:
      'Like a compass needle showing how closely a ship’s actual heading matches the course you dialed in.',
    tryThis:
      'Turn Directness up to +1.8, open Inside, and click across layers inside vs. outside the red band to see where alignment peaks.',
    target: { mode: 'inside' },
  },
  {
    id: 'layer-activity',
    category: 'inside',
    title: 'Layer activity (Activation Energy)',
    short:
      'Shows how strongly this layer’s numbers are firing overall—a quick gauge of how hard this layer worked on the word.',
    eli5: 'Activity is the L2 magnitude (energy) of the layer’s residual activation vector. Early layers usually have lower energy that ramps up as layers add information; sudden spikes often point to a layer doing heavy factual retrieval or formatting work.',
    analogy:
      'Like a VU meter on a mixing board showing how loud each channel is while a song plays.',
    tryThis:
      'Click from layer 0 up to the final layer in Inside and watch Activity climb—or skip a layer and see its activity drop.',
    target: { mode: 'inside' },
  },
  {
    id: 'layer-surgery',
    category: 'inside',
    title: 'Run layer: Skip / Once / Twice (Layer Surgery)',
    short:
      'Live brain surgery: skip a layer completely, run it normally, or loop it twice to give the model extra thinking steps.',
    eli5: 'Each transformer layer refines the hidden state. Setting a layer to Skip bypasses its math completely (testing if that layer even matters). Setting it to Twice runs the exact same layer twice in a row—like giving the model an extra loop of deliberation at that depth.',
    analogy:
      'Like letting a student skip a check-in step—or making them double-check their work twice before writing the answer.',
    tryThis:
      'In Inside, click a middle layer, toggle Skip or Twice, then go back to Chat and click Regenerate.',
    target: { mode: 'inside' },
  },
  {
    id: 'attention-heads',
    category: 'inside',
    title: 'Attention heads (Head Muting)',
    short:
      'Little spotlights that look back at earlier words. Bright red dots worked hardest on this word; click any dot to mute it.',
    eli5: 'Every layer splits its “reading” job across multiple attention heads. One head might track who “he” refers to, another tracks punctuation, another copies names. Clicking a head mutes its output to zero on the GPU so you can test which heads actually matter.',
    analogy:
      'Like a team of proofreaders where one checks grammar, one checks names, and one checks tone—and you can tap any one of them to sit out.',
    tryThis:
      'Click the two brightest red dots in Attention heads to mute them, then Regenerate in Chat to see what changed.',
    target: { mode: 'inside' },
  },
  {
    id: 'dla',
    category: 'inside',
    title: 'Attention vs. MLP (Direct Logit Attribution)',
    short:
      'Shows whether this word came more from looking back at the prompt (Attention) or from stored memory (MLP).',
    eli5: 'Each layer has two halves: Attention (which copies and mixes info from earlier words in the conversation) and MLP (the feed-forward memory bank that stores facts and patterns). Direct Logit Attribution measures how much each half pushed the chosen word’s final score up or down.',
    analogy:
      'Attention is looking at your open notes; MLP is remembering something from studying.',
    tryThis:
      'Compare a factual word (like a capital city—heavy MLP) against a copied word from your prompt (heavy Attention).',
    target: { mode: 'inside' },
  },

  /* ============================================================
     LAB · FIND
     ============================================================ */
  {
    id: 'neurons',
    category: 'find',
    title: 'Concept Neurons (MLP Down-Projection)',
    short:
      'Searches the model’s weights directly for individual MLP neurons that push toward or away from a word—no prompting needed.',
    eli5: 'Each column of an MLP down-projection matrix is a single neuron’s “output vector.” By multiplying those columns against the model’s vocabulary, MyML finds the exact neurons that promote a concept (like “sorry” or “money”) and lets you mute, boost, or mount any neuron as a live dial.',
    analogy:
      'Like searching a giant switchboard for the exact wire labeled “apologize” and putting a dimmer switch on it.',
    tryThis:
      'Search “sorry” or “code”, click the top neuron, press Mute or Boost, or click Add as dial.',
    target: { mode: 'lab', labTool: 'neurons' },
  },
  {
    id: 'neuron-strength',
    category: 'find',
    title: 'Neuron Strength: Mute / Normal / Boost',
    short:
      'Live weight edit on one single neuron: Mute sets it to 0× (silenced), Normal keeps 1×, and Boost amplifies it to 2.5×.',
    eli5: 'Instead of editing a whole layer, Strength multiplies just that one neuron’s output column inside the GPU weight matrix. Muting zeroes that neuron out completely so it can never fire; Boosting scales its weight by 2.5× so whenever it fires, it speaks much louder.',
    analogy:
      'Like reaching into a choir and telling one specific singer to go silent (Mute) or step up to a microphone (Boost).',
    tryThis:
      'Find a neuron for “sorry”, set Strength to Mute, then ask the model a question where it usually apologizes.',
    target: { mode: 'lab', labTool: 'neurons' },
  },
  {
    id: 'weight-axes',
    category: 'find',
    title: 'Weight Axes (SVD)',
    short:
      'Finds the strongest hidden “personality directions” baked inside a single layer’s weight matrix using math (SVD).',
    eli5: 'Singular Value Decomposition (SVD) breaks a layer’s weight matrix into its biggest main axes—ranked by how much signal they carry (Sigma). Translating each axis into vocabulary words reveals built-in concepts the model learned during training without you ever writing a prompt.',
    analogy:
      'Like shining an X-ray through a crystal to find its natural grain lines.',
    tryThis:
      'Pick a middle-to-late layer (like 16–22), click Extract axes, and click Add as dial on an interesting axis.',
    target: { mode: 'lab', labTool: 'weight-axes' },
  },
  {
    id: 'svd-layer',
    category: 'find',
    title: 'SVD Layer & Sigma (Singular Value)',
    short:
      'Layer picks which depth of the brain to X-ray; Sigma measures how strong and dominant each discovered axis is.',
    eli5: 'Every transformer layer has its own weight matrix specializing in different abstractions. Early layers show token/syntax axes; deeper layers show tone, topics, and style. Sigma (the singular value) is the strength of each axis—higher Sigma means that direction accounts for more of what the layer actually writes.',
    analogy:
      'Layer picks which floor of a building to inspect; Sigma tells you which load-bearing pillars carry the most weight on that floor.',
    tryThis:
      'Run Extract axes on Layer 4 (mostly word parts) vs. Layer 20 (higher-level concepts) and compare the top words and Sigma scores.',
    target: { mode: 'lab', labTool: 'weight-axes' },
  },
  {
    id: 'word-math',
    category: 'find',
    title: 'Word Math (Embedding Geometry)',
    short:
      'Adds and subtracts words inside the model’s built-in dictionary map (like king − man + woman = queen).',
    eli5: 'Before layer 0 even runs, every word in the vocabulary lives at a coordinate in high-dimensional space. Similar words live near each other, and relationships (like country→capital or male→female) are straight arrows you can add and subtract.',
    analogy:
      'Like a 3D map of meaning where “Paris − France + Japan” lands right next to “Tokyo”.',
    tryThis:
      'Click one of the preset chips (king − man + woman or Paris − France + Japan), or type your own words.',
    target: { mode: 'lab', labTool: 'word-math' },
  },
  {
    id: 'word-math-ops',
    category: 'find',
    title: 'Add (+) / Subtract (−) & Match (Cosine Similarity)',
    short:
      'Adds the coordinates of your (+) words, subtracts the (−) words, and ranks the nearest words in the dictionary by cosine match (0 to 1).',
    eli5: 'Put the concepts you want to combine in Add (+) separated by commas, and the piece you want to remove in Subtract (−). MyML computes the resulting target vector and compares its angle against every token in the vocabulary—Match near 1.00 means the vectors point almost identically.',
    analogy:
      'Like giving GPS directions: start at “Paris”, undo the arrow from “France”, follow the arrow to “Japan”, and see which city pin is closest.',
    tryThis:
      'Try Add: "dog, kitten" and Subtract: "cat" to see if the model lands on "puppy".',
    target: { mode: 'lab', labTool: 'word-math' },
  },

  /* ============================================================
     LAB · EDIT
     ============================================================ */
  {
    id: 'transplant',
    category: 'edit',
    title: 'Activation Transplant (Patching)',
    short:
      'Copies the model’s mid-brain thoughts from Prompt A and pastes them into Prompt B to prove which layers store a fact.',
    eli5: 'We run Prompt A (“The capital of France is”) and save its hidden activations. Then we run Prompt B (“The capital of Italy is”), overwrite its middle layers with Prompt A’s activations, and watch Prompt B suddenly answer “Paris” instead of “Rome”. That proves those exact layers carry the concept.',
    analogy:
      'Like swapping the memory chip between two robots mid-sentence so Robot B finishes Robot A’s thought.',
    tryThis:
      'Leave the default France/Italy prompts, click Transplant, and slide the Layer range to see which exact layers flip Rome → Paris.',
    target: { mode: 'lab', labTool: 'transplant' },
  },
  {
    id: 'transplant-layers',
    category: 'edit',
    title: 'Transplant Layer Range',
    short:
      'Controls which consecutive layers get copied from Prompt A into Prompt B—narrowing it reveals the exact layers that hold the answer.',
    eli5: 'If you copy every layer, Prompt B always turns into Prompt A. By dragging the start and end thumbs to a narrow band (like layers 12–18), you can pinpoint the exact depth where the model retrieves “Paris” vs. where it is still just reading the words.',
    analogy:
      'Like swapping just chapters 4–6 of a novel instead of the whole book to see which chapters change the ending.',
    tryThis:
      'Shrink the red layer range down to 4 layers wide and slide it earlier vs. later to find the narrowest window that still flips the answer.',
    target: { mode: 'lab', labTool: 'transplant' },
  },
  {
    id: 'transplant-scope',
    category: 'edit',
    title: 'Which word: Last word vs. All words',
    short:
      'Chooses whether to transplant only the final prediction slot (Last word) or every token position across the prompt (All words).',
    eli5: 'At the very last token of a prompt (“...is”), the model has already gathered the answer it is about to output. Last word patches just that final position so you test pure decision state; All words copies activations across the entire prompt sequence.',
    analogy:
      'Last word swaps just the conclusion at the bottom of the page; All words swaps the notes in every margin along the way.',
    tryThis:
      'Run Transplant on Last word first—you’ll be surprised how cleanly swapping a single token position flips the answer.',
    target: { mode: 'lab', labTool: 'transplant' },
  },
  {
    id: 'transplant-part',
    category: 'edit',
    title: 'What to move: Everything / Attention / MLP',
    short:
      'Targets whether the transplant swaps the full residual thought (Everything) or focuses on Attention vs. MLP contributions.',
    eli5: 'Each layer updates the thought stream via Attention (routing context from earlier words) and MLP (recalling stored facts). Choosing Everything moves the full residual stream; focusing on Attention or MLP helps separate whether the fact was copied from context or pulled from memory.',
    analogy:
      'Deciding whether to swap a person’s whole notepad (Everything), just their bookmark tabs (Attention), or just their flashcards (MLP).',
    tryThis:
      'Compare factual prompts (like capitals) against copying prompts (like repeating a name) to see how different parts behave.',
    target: { mode: 'lab', labTool: 'transplant' },
  },
  {
    id: 'compress',
    category: 'edit',
    title: 'Compress (Bit-Crush & Wanda Pruning)',
    short:
      'Shrinks model precision down to 4/3/2/1-bit or zeroes out the least important weights (Wanda) live on your GPU.',
    eli5: 'Bit precision rounds every weight down to fewer bits (1-bit means every weight is just +1 or −1 times a scale!). Wanda pruning runs a short calibration sentence to see which weights barely get used and zeroes out the weakest ones. You can immediately feel how much compression a model survives—and restore pristine 8-bit weights with one click.',
    analogy:
      'Bit-crush is turning a photo from 16 million colors down to black-and-white. Wanda pruning is trimming dead branches off a tree while keeping the thick trunk.',
    tryThis:
      'Click 2b or 1b, watch the live layer progress bar, test a Chat prompt to see how it behaves, then click Restore weights.',
    target: { mode: 'lab', labTool: 'compress' },
  },
  {
    id: 'bit-precision',
    category: 'edit',
    title: 'Bit Precision: 8b / 4b / 3b / 2b / 1b',
    short:
      'Controls how many bits of detail each weight gets—8b is sharp and full quality; 2b and 1b crush weights to extreme low precision.',
    eli5: 'Inside the GPU, weights are stored with 8-bit integers (256 distinct levels per block). Picking 4b rounds them to 16 levels, 3b to 8 levels, 2b to 4 levels, and 1b (BitNet-style) snaps every weight to just +1 or −1 times its block scale. Most models stay coherent at 4b, get quirky at 3b, and start glitching at 2b–1b.',
    analogy:
      'Like reducing a palette from 256 shades of gray (8b) down to 4 shades (2b) or pure black-and-white ink (1b).',
    tryThis:
      'Tap 4b, chat a quick question, then tap 2b and 1b to hear the exact tipping point where grammar breaks—then hit 8b or Restore weights.',
    target: { mode: 'lab', labTool: 'compress' },
  },
  {
    id: 'wanda-pruning',
    category: 'edit',
    title: 'Wanda Pruning (Weights × Activations)',
    short:
      'Deletes the chosen percentage of least-useful weights by scoring each weight’s size multiplied by how strongly it actually activates.',
    eli5: 'Naively deleting small weights breaks models because some small weights multiply huge signals. Wanda (“Pruning by Weights and Activations”) runs your calibration prompt first, measures how big each input activation is, and zeroes out the lowest |weight| × |activation| entries—often letting you erase 30–50% of weights with minimal damage.',
    analogy:
      'Instead of firing the quietest workers, you check who has both the smallest job AND the least traffic, and trim only truly idle desks.',
    tryThis:
      'Slide Wanda pruning to 30%, click Prune weights, test Chat, then push to 60% to see where the model starts forgetting facts.',
    target: { mode: 'lab', labTool: 'compress' },
  },
  {
    id: 'calibration-prompt',
    category: 'edit',
    title: 'Calibration Prompt (Wanda Activation Probe)',
    short:
      'A sample sentence run through the model before pruning so Wanda knows which weights are actively used on text you care about.',
    eli5: 'Wanda needs real activation magnitudes to decide which weights matter. Whatever text you put in Calibration prompt gets run through the model first—so weights that light up on that topic or style get protected, while weights that stay quiet on it are first in line to be pruned.',
    analogy:
      'Like watching rush-hour traffic on a street before deciding which side lanes are safe to close.',
    tryThis:
      'Paste a snippet of code or your own writing style into Calibration prompt, prune at 40%, and see how well that domain survives.',
    target: { mode: 'lab', labTool: 'compress' },
  },
  {
    id: 'blend',
    category: 'edit',
    title: 'Blend (SLERP, TIES & DARE)',
    short:
      'Mixes two steering dials smoothly (SLERP) or merges multiple trained LoRA adapters into one (TIES / DARE).',
    eli5: 'Adding two vectors normally shrinks their strength; SLERP rotates smoothly along a sphere so the blended dial keeps full power. For LoRA adapters, TIES drops tiny noisy weights and resolves sign conflicts by majority vote, while DARE randomly drops weights and rescales survivors so merged skills don’t fight each other.',
    analogy:
      'Like mixing two paint colors cleanly without turning them muddy gray.',
    tryThis:
      'Adjust the Mix balance slider between your top two dials, click Blend into dial, and test the hybrid personality in Chat.',
    target: { mode: 'lab', labTool: 'blend' },
  },
  {
    id: 'slerp-linear',
    category: 'edit',
    title: 'Interpolation: SLERP vs. Linear',
    short:
      'SLERP rotates smoothly along an arc to keep full steering strength; Linear does a straight weighted average between two dials.',
    eli5: 'Steering vectors live on the surface of a high-dimensional sphere. Linear interpolation cuts straight through the middle of the sphere, which makes a 50/50 mix slightly shorter (weaker) when two traits point at a wide angle. SLERP (Spherical Linear Interpolation) walks along the curved surface so the blended dial keeps its full punch.',
    analogy:
      'Linear tunnels straight through the Earth between two cities; SLERP flies along the globe’s surface at constant altitude.',
    tryThis:
      'Leave Interpolation on SLERP for most dial mixes, or switch to Linear if you want a softer, averaged blend.',
    target: { mode: 'lab', labTool: 'blend' },
  },
  {
    id: 'mix-balance',
    category: 'edit',
    title: 'Mix Balance (Blend Ratio)',
    short:
      'Sets the split between your first and second dial (e.g. 50 / 50 for an equal hybrid, or 80 / 20 for a subtle tint).',
    eli5: 'Dragging left gives more weight to Dial 1; dragging right gives more weight to Dial 2. Clicking "Blend into dial" creates a brand-new combined dial mounted right in your Chat sidebar so you can control the hybrid trait with a single slider.',
    analogy:
      'Like a DJ crossfader deciding how much of Track A vs. Track B goes into the final mix.',
    tryThis:
      'Try 70 / 30 between Directness and Skepticism, click Blend into dial, and test the new dial back in Chat.',
    target: { mode: 'lab', labTool: 'blend' },
  },
  {
    id: 'xy-pad',
    category: 'edit',
    title: '2D XY Personality Pad',
    short:
      'Drag one dot across a 2D grid of up to four corner dials to morph across multiple traits at once—apply live to Chat or mint a hybrid dial.',
    eli5: 'Instead of tweaking one slider at a time, the XY Pad places up to four dials on the four corners of a dot-matrix square and computes smooth bilinear weights from where you drop the red dot. Click "Apply live to dials" to push those exact weights straight to Chat, or "Blend into dial" to fuse them into a single vector.',
    analogy:
      'Like a 2D joystick mixer on a synthesizer blending four instruments at once as you move your thumb.',
    tryThis:
      'Open Lab → Blend, drag the red dot toward the corner between Directness and Lateral thinking, and click Apply live to dials.',
    target: { mode: 'lab', labTool: 'blend' },
  },
  {
    id: 'ties-dare',
    category: 'edit',
    title: 'LoRA Merge: Linear / TIES / DARE',
    short:
      'Three ways to merge multiple LoRA adapters into one: Linear averages them; TIES trims noise & votes on signs; DARE randomly drops & rescales.',
    eli5: 'When you train two separate LoRAs and merge them, weights often clash. Linear simply averages them. TIES (Trim, Elect Sign, Merge) zeroes tiny weights and keeps only values that agree on the winning +/− direction. DARE (Drop And REscale) randomly drops half the deltas and rescales the rest—surprisingly preventing interference between skills.',
    analogy:
      'Linear blends two recipes by averaging every ingredient; TIES throws out pinches of noise and votes on sweet vs. salty; DARE lets each chef take turns on half the spices.',
    tryThis:
      'Train two different LoRAs in Lab → Fine-tune, then return to Blend to merge them with TIES or DARE and fuse into the model.',
    target: { mode: 'lab', labTool: 'blend' },
  },
  {
    id: 'features',
    category: 'edit',
    title: 'Features (Sparse Autoencoder / SAE)',
    short:
      'Unpacks tangled brain layers into clean, human-readable concepts you can boost or suppress individually.',
    eli5: 'Regular neurons multitask (one neuron might fire for both French words and recipes). A Sparse Autoencoder (SAE) expands a layer into thousands of sparse features where only a handful turn on at once—each representing one clean concept. Clamping a feature builds a surgical steering dial.',
    analogy:
      'Like separating a blended smoothie back into individual strawberries, bananas, and ice.',
    tryThis:
      'Click Demo SAE (or drop a .safetensors SAE), enter a probe sentence, click Inspect features, and drag any clamp slider.',
    target: { mode: 'lab', labTool: 'features' },
  },
  {
    id: 'sae-layer',
    category: 'edit',
    title: 'SAE Layer & Probe Prompt',
    short:
      'Layer selects which layer the Sparse Autoencoder reads; Probe prompt is the sentence you feed in to see which concepts light up.',
    eli5: 'An SAE is attached to one specific layer of the transformer. When you click Inspect features, MyML runs your Probe prompt up to that layer, encodes its residual stream through the SAE, and ranks the top active features that fired on your sentence.',
    analogy:
      'Layer chooses which slice of an MRI scan to look at; Probe prompt is the flashcard you show the patient during the scan.',
    tryThis:
      'Load Demo SAE at a middle layer, run Inspect features on two totally different sentences, and compare which feature IDs light up.',
    target: { mode: 'lab', labTool: 'features' },
  },
  {
    id: 'sae-clamp',
    category: 'edit',
    title: 'Feature Clamping (−3 to +3)',
    short:
      'Forces a single SAE feature higher (+) to inject that concept, or negative (−) to suppress it during generation.',
    eli5: 'Dragging a feature’s clamp slider turns that SAE decoder direction into a live steering nudge at the SAE’s layer. Positive values push the model to express that feature strongly; negative values pull the model away from it.',
    analogy:
      'Like pinning a single light switch dim or bright on a giant stage lighting board.',
    tryThis:
      'Inspect a prompt, drag the top feature’s slider to +2.0 or −2.0, and test how Chat responds.',
    target: { mode: 'lab', labTool: 'features' },
  },

  /* ============================================================
     LAB · SAMPLING & SETTINGS
     ============================================================ */
  {
    id: 'sampling',
    category: 'generate',
    title: 'Sampling Overview',
    short:
      'Controls how the model picks the next word from its probability list—balancing crisp accuracy against creative variety.',
    eli5: 'At every step, the AI outputs a score (logit) for every word in its 128k–151k vocabulary. A sampler turns those scores into probabilities, trims unlikely garbage words (Top-K, Top-P, Min-P, Top-nσ), penalizes repetition (DRY), and rolls a weighted die scaled by Temperature—or lets Entropix adjust automatically.',
    analogy:
      'The model writes a ranked menu of possible next words; the sampler is the diner deciding whether to always order #1 or try something interesting.',
    tryThis:
      'Open Lab → Sampling and click Generate to watch each word colored by how confident or torn the model was.',
    target: { mode: 'lab', labTool: 'sampling' },
  },
  {
    id: 'temperature',
    category: 'generate',
    title: 'Temperature (Randomness)',
    short:
      'Controls how bold or predictable word choices are. 0.0 always picks the #1 word; 0.7 is balanced; 1.2+ gets wild and creative.',
    eli5: 'Before rolling the dice on the next token, Temperature divides every word’s logit score. Low temperature sharpens the gap so the #1 word wins almost every time (great for facts and code). High temperature flattens the curve so runner-up words get a real chance (great for brainstorming, risky above 1.2).',
    analogy:
      'Like a creativity dial on a storyteller: 0.0 reads strictly from the textbook, 0.7 improvises naturally, 1.8 speaks in surreal riddles.',
    tryThis:
      'Open Settings, test the same question at 0.00 (identical every time) vs. 1.20 (surprising phrasing).',
    target: { mode: 'lab', labTool: 'sampling' },
  },
  {
    id: 'top-p',
    category: 'generate',
    title: 'Top-P (Nucleus Sampling)',
    short:
      'Keeps only the smallest set of top words whose probabilities add up to P (e.g. 0.90 = top 90% of probability mass).',
    eli5: 'Sometimes the model is 95% sure of just 2 words; other times 30 words are equally plausible. Top-P adapts automatically: it sorts candidates from most to least likely, keeps just enough words to hit your threshold (like 0.90), and throws away the long tail of nonsense tokens.',
    analogy:
      'Like inviting only the top candidates who account for 90% of the vote, whether that’s 2 finalists or 20.',
    tryThis:
      'Lower Top-P to 0.50 in Settings for tighter, safer wording, or raise it to 0.95 for looser phrasing.',
    target: { mode: 'chat' },
  },
  {
    id: 'top-k',
    category: 'generate',
    title: 'Top-K (Candidate Cutoff)',
    short:
      'Hard cap on how many top words can even be considered at each step (e.g. 40 = pick only from the top 40 words; 0 = off).',
    eli5: 'Even if a model has 151,000 tokens in its dictionary, Top-K slices the list down to only the K highest-scoring tokens before sampling. Lower K (like 10–20) keeps replies focused; 0 disables the cap so Min-P or Top-P decides alone.',
    analogy:
      'Like a talent show that only lets the top 40 auditions onto the stage—nobody ranked #41 or lower can win.',
    tryThis:
      'Try setting Top-K to 5 in Settings for very tight vocabulary, or 40 for everyday chat.',
    target: { mode: 'chat' },
  },
  {
    id: 'max-tokens',
    category: 'generate',
    title: 'Max Tokens (Reply Length Limit)',
    short:
      'Sets the maximum number of tokens (roughly ¾ of a word each) the model will write in one reply. Pick a preset or enter any custom limit.',
    eli5: 'Models stop automatically when they emit an end-of-turn token, or when they hit Max Tokens—whichever comes first. Shorter limits (48–72) keep quick steering tests snappy; longer custom limits (200–512+) let the model write full paragraphs or code.',
    analogy:
      'Like setting a word-count cap on a reply—short for quick A/B tests, longer when you want the full story.',
    tryThis:
      'Open Settings, click 48/72/128/256 or type any custom number (16–1024) into the custom Max tokens box.',
    target: { mode: 'chat' },
  },
  {
    id: 'entropix',
    category: 'generate',
    title: 'Sampler: Standard vs. Entropix',
    short:
      'Standard uses fixed sampling settings on every word; Entropix watches live uncertainty and auto-tunes temperature at every token.',
    eli5: 'With Standard sampling, every single word uses the exact same Temperature. Entropix measures both entropy (how unsure the model is) and varentropy (whether there are a few competing forks) before every token—staying sharp and low-temperature when Flowing, and opening up exploration at real decision forks.',
    analogy:
      'Standard is cruise control locked at one speed; Entropix is an automatic transmission that shifts smoothly for straightaways vs. intersections.',
    tryThis:
      'Switch Sampler to Entropix in Lab → Sampling, click Generate, and watch the Flowing / Exploring / Branching counts update live.',
    target: { mode: 'lab', labTool: 'sampling' },
  },
  {
    id: 'entropix-states',
    category: 'generate',
    title: 'Flowing / Exploring / Branching / Resampling',
    short:
      'The four live confidence states Entropix detects on every token based on entropy (uncertainty) and varentropy (spread of forks).',
    eli5: 'Flowing (low entropy, low varentropy): the model knows the next word cold. Exploring / Uncertain (high entropy, low varentropy): many words look equally okay, so it gently explores. Branching (low-mid entropy, high varentropy): 2–3 distinct continuations are fighting for the lead (highlighted in red). Resampling (high entropy + high varentropy): the model is genuinely conflicted and boosts care before committing.',
    analogy:
      'Flowing is cruising down a one-lane road; Branching is arriving at a sharp fork in the road where left and right lead to totally different stories.',
    tryThis:
      'Look at the red-highlighted words in Lab → Sampling—they are almost always the exact nouns or adjectives where the sentence pivoted.',
    target: { mode: 'lab', labTool: 'sampling' },
  },
  {
    id: 'min-p',
    category: 'generate',
    title: 'Min-P (Relative Probability Cutoff)',
    short:
      'Drops any word whose probability is less than Min-P times the #1 word’s probability—scaling cleanly with how confident the model is.',
    eli5: 'If the top word has 80% probability and Min-P is 0.05, any word below 4% (0.05 × 80%) gets cut. If the top word only has 20% probability, the cutoff automatically lowers to 1% so plausible alternatives survive. It keeps high-temperature writing coherent far better than Top-K alone.',
    analogy:
      'Like a race cutoff that says “you must finish within 5% of the winner’s speed”—strict when there’s a runaway leader, generous in a close pack.',
    tryThis:
      'In Lab → Sampling, raise Temperature to 1.1 and set Min-P to 0.08 to get creative phrasing without gibberish.',
    target: { mode: 'lab', labTool: 'sampling' },
  },
  {
    id: 'top-n-sigma',
    category: 'generate',
    title: 'Top-nσ (Standard-Deviation Cutoff)',
    short:
      'Keeps only tokens within n standard deviations (σ) of the top score—automatically separating real candidates from flat background noise.',
    eli5: 'Instead of cutting by probability after softmax, Top-nσ looks directly at raw logit scores, calculates their standard deviation (σ), and keeps only words within n×σ of the highest logit. Lower values (0.5–1.0) cut aggressively; 0 turns it off.',
    analogy:
      'Like grading on a bell curve and keeping only the top cluster of standout scores while ignoring the flat crowd below.',
    tryThis:
      'Slide Top-nσ down to 0.5 vs. up to 1.8 in Lab → Sampling and watch how the Branching rate changes.',
    target: { mode: 'lab', labTool: 'sampling' },
  },
  {
    id: 'dry-sampling',
    category: 'generate',
    title: 'DRY (Don’t Repeat Yourself)',
    short:
      'Detects repeating phrases as the model writes and penalizes words that would continue a loop—stopping repetitive ruts.',
    eli5: 'Small models love getting stuck repeating the same phrase over and over. DRY scans the recent output for any matching multi-token sequence and exponentially lowers the score of the token that would extend that repetition, breaking loops without banning normal words like “the”.',
    analogy:
      'Like nudging a DJ’s needle forward the instant a vinyl record starts skipping on the same bar.',
    tryThis:
      'Toggle DRY ON in Lab → Sampling when generating longer or high-creativity text to eliminate phrasing loops.',
    target: { mode: 'lab', labTool: 'sampling' },
  },
  {
    id: 'xtc-sampling',
    category: 'generate',
    title: 'XTC (Exclude Top Choices)',
    short:
      'Intentionally drops the most obvious cliché word half the time when multiple strong choices exist—forcing fresher, less robotic phrasing.',
    eli5: 'AI models often default to predictable stock phrases (“delve into”, “a testament to”). When at least two words exceed the XTC threshold, XTC randomly removes the #1 most obvious word so the model picks the clever #2 alternative instead.',
    analogy:
      'Like telling a writer: “your first instinct is a cliché—use your second-best word instead.”',
    tryThis:
      'Toggle XTC ON in Lab → Sampling and generate a tagline twice to see punchier, less generic word choices.',
    target: { mode: 'lab', labTool: 'sampling' },
  },
  {
    id: 'word-ban-magnet',
    category: 'generate',
    title: 'Word Ban & Magnet (Logit Bias)',
    short:
      'Ban (−∞) forbids specific words from ever being picked; Magnet (+4) pulls specific words strongly to the top of the model’s choices.',
    eli5: 'Right before sampling, MyML looks up the token IDs for your comma-separated words (matching lowercase, capitalized, and leading-space variants). Banned tokens get −100 added to their logit score so their probability becomes zero; Magnet tokens get +4.0 so the model weaves them into sentences naturally.',
    analogy:
      'Like playing Taboo with the AI: Ban puts forbidden words on the buzz list, while Magnet puts bonus words on a cue card.',
    tryThis:
      'Open Lab → Sampling, type "the, sorry, AI" into Ban words or "rocket" into Magnet words, and generate a reply in Sampling or Chat.',
    target: { mode: 'lab', labTool: 'sampling' },
  },
  {
    id: 'rope-time-warp',
    category: 'generate',
    title: 'RoPE Time-Warp (Position Scale)',
    short:
      'Stretches or compresses the model’s internal clock (RoPE angles) so earlier words feel much closer (<1×) or much farther away (>1×).',
    eli5: 'Transformers know word order by rotating Query and Key vectors by an angle proportional to token position (RoPE). Scaling that position multiplier below 1.0× makes distant words feel right next to each other (blending context dreamily); pushing it above 1.0× makes older words feel ancient so attention narrows to only the most recent few tokens.',
    analogy:
      'Like warping time perception: 0.3× is slow-motion photographic memory, 3.0× is goldfish short-term focus.',
    tryThis:
      'Open Settings → Physics, slide RoPE time-warp to 0.35× or 2.8×, and regenerate a multi-sentence Chat reply to feel rhythm and recall shift.',
    target: { mode: 'chat' },
  },
  {
    id: 'thought-fever',
    category: 'generate',
    title: 'Thought Fever (Activation Noise σ)',
    short:
      'Injects controlled Gaussian noise directly into middle-layer thoughts on the GPU—low values spark surreal leaps; high values melt coherence.',
    eli5: 'Unlike Temperature (which only adds randomness at the very last word-picking step), Thought Fever perturbs the hidden residual stream across the middle layers while preserving L2 norm. Subtle fever (0.08–0.18) creates wild lateral associations; strong fever (0.35+) lets you watch a model’s internal thought stream gradually dissolve.',
    analogy:
      'Temperature shuffles the final word menu; Thought Fever adds a gentle dreamlike static inside the thinking room itself.',
    tryThis:
      'Open Settings → Physics, nudge Thought fever to 0.15, regenerate in Chat, then crank it to 0.45 to see where meaning melts.',
    target: { mode: 'chat' },
  },

  /* ============================================================
     LAB · TRAIN
     ============================================================ */
  {
    id: 'dataset',
    category: 'train',
    title: 'Dataset Surprise & Eval',
    short:
      'Highlights which words in your dataset surprise the model most (red = confused) and scores whether your dials/edits actually improved it.',
    eli5: 'Perplexity measures how “surprised” the model is when reading your examples—lower is better. The Surprise Heatmap colors every token by its loss so you instantly spot where the model disagrees with your style. Running Eval compares the base model against your sculpted model on held-out pairs.',
    analogy:
      'Like grading a practice exam with a red highlighter on the exact words the model got wrong.',
    tryThis:
      'Upload or paste a .jsonl file (or use the built-in examples) and click Run eval.',
    target: { mode: 'lab', labTool: 'dataset' },
  },
  {
    id: 'surprise-nll',
    category: 'train',
    title: 'Surprise Score (NLL / Nats per token)',
    short:
      'Measures how shocked the model was by each word in your dataset: 0 = predicted it with 100% certainty; 5+ = totally unexpected (bright red).',
    eli5: 'NLL stands for Negative Log-Likelihood, measured in “nats” (natural-log bits). If the model gave the right word 90% probability, NLL is ~0.1 (quiet gray). If it gave that word 0.5% probability, NLL jumps above 5.0 (bright red). Hover any colored word to see what the model expected instead.',
    analogy:
      'Like a surprise meter while finishing someone’s sentences—0 means you guessed their exact word, 6 means it came completely out of left field.',
    tryThis:
      'Click Run eval in Lab → Dataset, select a row with a high score, and hover the bright red tokens to see the model’s top guess.',
    target: { mode: 'lab', labTool: 'dataset' },
  },
  {
    id: 'eval-holdout',
    category: 'train',
    title: 'Hold out for eval (Eval Split)',
    short:
      'Sets how many pairs are tested to measure whether your dials or fine-tune actually lowered perplexity compared to the unmodified base model.',
    eli5: 'Scoring on held-out pairs checks whether your edits generalize instead of just memorizing one sentence. Each bar turns green when your sculpted model beats the base model’s perplexity on that pair, or red if it got worse.',
    analogy:
      'Like keeping 8 flashcards aside for a pop quiz so you know you truly learned the material.',
    tryThis:
      'Turn up a dial in Chat, open Lab → Dataset, pick 8 pairs, click Run eval, and check how many bars turn green.',
    target: { mode: 'lab', labTool: 'dataset' },
  },
  {
    id: 'finetune',
    category: 'train',
    title: 'In-Browser LoRA Fine-Tune',
    short:
      'Trains a real low-rank adapter (LoRA) right inside your browser in seconds, then fuses it into the model or exports .safetensors.',
    eli5: 'Instead of retraining hundreds of millions of weights, LoRA freezes the base model and trains two tiny helper matrices (A and B) using real backpropagation and AdamW right in your browser. Once the loss drops near zero, you can fuse those learned weights straight into the GPU model or download a standard .safetensors file.',
    analogy:
      'Like sticking a thin transparent tracing sheet over a map and drawing your custom routes on it instead of redrawing the whole atlas.',
    tryThis:
      'Click Burn into LoRA in Lab → Fine-tune, watch the loss curve fall in real time, then click Fuse into model and chat with your newly trained style.',
    target: { mode: 'lab', labTool: 'fine-tune' },
  },
  {
    id: 'training-loss',
    category: 'train',
    title: 'Loss, step by step (Cross-Entropy Loss)',
    short:
      'Tracks how wrong the LoRA adapter is on your training pairs over time—a downward curve toward 0.0 means it is learning your targets.',
    eli5: 'At every training step, MyML measures the cross-entropy loss between what the model predicted and your target answer, then nudges the LoRA A and B weights downhill using AdamW. Watching loss drop from ~4.0 down toward ~0.2 confirms the adapter actually memorized the new behavior.',
    analogy:
      'Like tracking archery misses over 200 arrows—the smaller the distance to the bullseye, the tighter your aim.',
    tryThis:
      'Run Burn into LoRA and watch the red dot slide down the grid; if loss stalls high, try increasing Steps or Learning rate.',
    target: { mode: 'lab', labTool: 'fine-tune' },
  },
  {
    id: 'lora-rank',
    category: 'train',
    title: 'LoRA Rank: 2 / 4 / 8',
    short:
      'Controls how wide the trainable LoRA adapter is: Rank 2 is tiny and gentle; Rank 8 has more capacity to learn complex style or facts.',
    eli5: 'LoRA compresses a huge weight update into two skinny matrices of width R (the Rank). Rank 2 uses very few parameters and resists overfitting on 2–3 pairs; Rank 4 is a great default; Rank 8 gives more room to learn nuanced multi-pair styles at a slightly larger .safetensors size.',
    analogy:
      'Like the size of a cheat sheet: Rank 2 is a sticky note, Rank 4 is an index card, Rank 8 is a full notebook page.',
    tryThis:
      'Use Rank 4 for a single fact burn, or Rank 8 when training on 8+ style pairs.',
    target: { mode: 'lab', labTool: 'fine-tune' },
  },
  {
    id: 'lora-steps',
    category: 'train',
    title: 'Training Steps: 100 / 200 / 400',
    short:
      'How many AdamW gradient updates to run on your pairs. More steps push loss lower, but too many on tiny datasets can overfit.',
    eli5: 'Each step updates the LoRA weights slightly to better match your training pairs. 100 steps is super fast for light nudges; 200 is the sweet spot for strong style transfer; 400 burns facts in hard when loss hasn’t plateaued yet.',
    analogy:
      'How many times you rehearse a speech—enough to nail it smoothly without sounding stiffly memorized.',
    tryThis:
      'Start at 200 steps; if Final loss is still above 0.5, bump to 400 and re-run.',
    target: { mode: 'lab', labTool: 'fine-tune' },
  },
  {
    id: 'learning-rate',
    category: 'train',
    title: 'Learning Rate: Gentle / Normal / Fast',
    short:
      'Sets how big each weight update step is (AdamW step size). Gentle is steady; Fast learns rapidly but can overshoot.',
    eli5: 'Learning rate scales how far the optimizer moves the LoRA weights after every gradient step: Gentle (0.01) makes smooth, careful tweaks; Normal (0.02) balances speed and stability; Fast (0.04) converges quickly on small pair sets, though loss dots may bounce if set too high.',
    analogy:
      'How big of a stride you take while walking downhill in the fog—too tiny takes forever, too huge steps right past the valley.',
    tryThis:
      'Keep Normal for most runs; switch to Gentle if the loss curve looks jittery.',
    target: { mode: 'lab', labTool: 'fine-tune' },
  },

  /* ============================================================
     SAVE & EXPORT
     ============================================================ */
  {
    id: 'save-export',
    category: 'save',
    title: 'Save, Auto-Save & Export',
    short:
      'Your work auto-saves in your browser per model, and you can bookmark named snapshots or export .gguf, .safetensors, and share links.',
    eli5: 'MyML automatically saves your dials, layer surgery, sampler settings, custom datasets, and weight-edit recipes to local browser storage (OPFS) so refreshing the page never wipes your work. From Save & Export you can also bookmark named snapshots or take your edits into external tools.',
    analogy:
      'Like video game auto-save plus manual save slots—and export cartridges that plug into llama.cpp and PyTorch.',
    tryThis:
      'Click Save in the top-right bar to bookmark your current setup or download a backup.',
    target: { mode: 'chat' },
  },
  {
    id: 'workspace-snapshots',
    category: 'save',
    title: 'Workspace Snapshots & .myml.json',
    short:
      'Named save slots stored inside your browser, plus portable .myml.json files you can back up or send to another machine.',
    eli5: 'A snapshot captures your entire workspace for the active model—every custom dial, slider position, baked weight recipe, bit precision, layer bypass/loop, muted heads, sampler settings, dataset, and trained LoRA. Load any snapshot in one click to jump straight back to that exact experiment.',
    analogy:
      'Like saving named presets on a synthesizer so you can recall an entire patch instantly.',
    tryThis:
      'Open Save, name your current setup (e.g. "Direct + 4b"), click Save, then try downloading a .myml.json backup.',
    target: { mode: 'chat' },
  },
  {
    id: 'control-vector-gguf',
    category: 'save',
    title: 'Control Vector (.gguf)',
    short:
      'Exports your combined active dials as a standard llama.cpp control vector file so you can run the exact same personality in llama-cli.',
    eli5: 'MyML blends all your active steering dials into one per-layer F32 vector and writes a spec-compliant GGUF v3 control vector file. Pass it to llama.cpp with "--control-vector myml-mix.gguf", or import any existing control vector .gguf back into MyML as a dial.',
    analogy:
      'Like exporting a photo filter LUT that works identically in other apps.',
    tryThis:
      'Turn up one or two dials, open Save, click Download myml-mix.gguf, and copy the ready-to-run llama-cli command.',
    target: { mode: 'chat' },
  },
  {
    id: 'lora-safetensors',
    category: 'save',
    title: 'LoRA Adapter (.safetensors)',
    short:
      'Downloads your browser-trained LoRA matrices (A and B) in the standard Hugging Face .safetensors binary format.',
    eli5: 'Safetensors is the safe, fast tensor format used by PyTorch, Hugging Face PEFT, and llama.cpp converters. Exporting your adapter lets you inspect, archive, or load the weights you trained in MyML outside the browser.',
    analogy:
      'Like exporting a custom song stem as a standard WAV file any studio tool can open.',
    tryThis:
      'Train a quick LoRA in Lab → Fine-tune, then download its .safetensors file from the card or Save drawer.',
    target: { mode: 'lab', labTool: 'fine-tune' },
  },
  {
    id: 'share-dial-link',
    category: 'save',
    title: 'Shareable Dial Link (Int8 URL Patch)',
    short:
      'Compresses your active dial mix into an int8 base64 string right inside the URL (#patch=…) so anyone can load it by opening the link.',
    eli5: 'Instead of uploading anything to a server, MyML quantizes your active steering vector to compact 8-bit integers and encodes it into the URL hash. Anyone who opens that link with the same model automatically gets your exact dial mounted in their browser.',
    analogy:
      'Like sharing a Mario Maker level code—the entire custom behavior fits inside one copy-pasteable link.',
    tryThis:
      'Adjust your dials, open Save, click Copy mix link, and paste it in a new tab.',
    target: { mode: 'chat' },
  },
];

export const GUIDE_TOPIC_MAP: Record<string, GuideTopic> = Object.fromEntries(
  GUIDE_TOPICS.map((t) => [t.id, t]),
);

/** "Behavior Dials (Steering)" -> { name: "Behavior Dials", term: "Steering" } */
export function splitTitle(title: string): { name: string; term: string | null } {
  const m = title.match(/^(.*?)\s*\((.+)\)$/);
  return m ? { name: m[1], term: m[2] } : { name: title, term: null };
}
