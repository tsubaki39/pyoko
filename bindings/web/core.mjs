// @ts-self-types="./core.d.mts"
import {
  controlError,
  createFrame,
  createLipSyncFrame,
  DialogueEvent,
  encodeEmotion,
  Frontend,
  Persona,
  PROTOCOL_VERSION,
  resolveEnum,
  resolvePartialTick,
  resolveSettings,
  resolveTick,
  validateSampleRate,
  WORKLET_LAYOUT,
  writeFrameWordSlice,
  writeLipSyncPair,
  writeLipSyncWordSlice,
  writePairToFrame,
} from "./protocol.mjs";

export { createFrame, createLipSyncFrame, Parameters } from "./protocol.mjs";
export { LIVE2D_PROFILE, Profile, VRM0_PROFILE, VRM1_PROFILE } from "./retargeter.mjs";

const { LIP_SYNC_WORDS, BATCH_CAPACITY, CAPACITY, FRAME_WORDS, PAIR_WORDS } = WORKLET_LAYOUT;
const call = Symbol();

function apiFor(wasm) {
  const instance = wasm instanceof WebAssembly.Module ? new WebAssembly.Instance(wasm) : wasm;
  const api = instance?.exports;
  if (api?.protocol_version?.() !== PROTOCOL_VERSION) {
    throw new Error("Incompatible Pyoko WASM protocol");
  }
  return api;
}

function createHandle(api, { sampleRate, frontend = "micro", weights }, persona) {
  validateSampleRate(sampleRate);
  const estimator = resolveEnum(frontend, Frontend, "frontend");
  if (weights === undefined) {
    const handle = persona === undefined
      ? api.lip_sync_create(sampleRate, estimator)
      : api.character_create(sampleRate, estimator, persona);
    if (!handle) throw new Error("Pyoko stream creation failed (or weights not bundled in WASM)");
    return handle;
  }
  if (estimator !== Frontend.micro) {
    throw new RangeError("Pyoko weights require the micro frontend");
  }
  const bytes = weights instanceof ArrayBuffer
    ? new Uint8Array(weights)
    : ArrayBuffer.isView(weights)
    ? new Uint8Array(weights.buffer, weights.byteOffset, weights.byteLength)
    : undefined;
  if (!bytes) throw new TypeError("Pyoko core weights must be a BufferSource");
  if (!bytes.length) throw new Error("Invalid PYKO weights payload");
  const ptr = api.wasm_alloc(bytes.length);
  if (!ptr) throw new Error("Failed to allocate Pyoko weights staging buffer");
  try {
    new Uint8Array(api.memory.buffer, ptr, bytes.length).set(bytes);
    const handle = persona === undefined
      ? api.lip_sync_create_with_weights(sampleRate, ptr, bytes.length)
      : api.character_create_with_weights(sampleRate, ptr, bytes.length, persona);
    if (!handle) throw new Error("Invalid PYKO weights payload");
    return handle;
  } finally {
    api.wasm_free(ptr, bytes.length);
  }
}

class Stream {
  #api;
  #handle;
  #sampleRate;
  #lookahead;
  #stride;
  #create;
  #decode;
  #samplePair;
  #buffer;
  #pcm;
  #pairWords;
  #pairFloats;
  #batchWords;
  #batchFloats;
  #count = 0;

  constructor(api, handle, sampleRate, lipSync) {
    this.#api = api;
    this.#handle = handle;
    this.#sampleRate = sampleRate;
    this.#lookahead = api.stream_lookahead_ticks(handle);
    this.#stride = lipSync ? LIP_SYNC_WORDS : FRAME_WORDS;
    this.#create = lipSync ? createLipSyncFrame : createFrame;
    this.#decode = lipSync ? writeLipSyncWordSlice : writeFrameWordSlice;
    this.#samplePair = lipSync ? writeLipSyncPair : writePairToFrame;
  }

  get sampleRate() {
    return this.#sampleRate;
  }

  get lookaheadTicks() {
    return this.#lookahead;
  }

  get frameWords() {
    return this.#stride;
  }

  get disposed() {
    return this.#handle === 0;
  }

  #syncViews() {
    if (this.disposed) throw new Error("Pyoko stream has been disposed");
    const api = this.#api;
    const buffer = api.memory.buffer;
    if (this.#buffer === buffer) return;
    const pair = api.stream_pair_ptr(this.#handle);
    const batch = api.stream_batch_ptr(this.#handle);
    this.#pcm = new Float32Array(buffer, api.stream_pcm_ptr(this.#handle), CAPACITY);
    this.#pairWords = new Int32Array(buffer, pair, 2 * this.#stride);
    this.#pairFloats = new Float32Array(buffer, pair, 2 * this.#stride);
    this.#batchWords = new Int32Array(buffer, batch, BATCH_CAPACITY * this.#stride);
    this.#batchFloats = new Float32Array(buffer, batch, BATCH_CAPACITY * this.#stride);
    this.#buffer = buffer;
  }

  get pcm() {
    this.#syncViews();
    return this.#pcm;
  }

  get pairWords() {
    this.#syncViews();
    return this.#pairWords;
  }

  get batchWords() {
    this.#syncViews();
    return this.#batchWords;
  }

  pushPcm(count) {
    if (!Number.isInteger(count) || count < 0 || count > CAPACITY) {
      throw new RangeError("Pyoko PCM sample count exceeds stream capacity");
    }
    return this.#count = this[call]("stream_push", count);
  }

  flushPcm(partialTick = "keep") {
    return this.#count = this[call]("stream_flush", resolvePartialTick(partialTick));
  }

  readFrame(index, frame = this.#create()) {
    this.#syncViews();
    if (!Number.isInteger(index) || index < 0 || index >= this.#count) {
      throw new RangeError("Pyoko frame index outside the current batch");
    }
    return this.#decode(this.#batchWords, this.#batchFloats, index * this.#stride, frame);
  }

  read(frame = this.#create()) {
    this.#syncViews();
    return this.#decode(this.#pairWords, this.#pairFloats, this.#stride, frame);
  }

  push(pcm) {
    if (!(pcm instanceof Float32Array)) throw new TypeError("Pyoko expects PCM in a Float32Array");
    const frames = [];
    for (let offset = 0; offset < pcm.length; offset += CAPACITY) {
      const count = Math.min(CAPACITY, pcm.length - offset);
      this.pcm.set(pcm.subarray(offset, offset + count));
      const emitted = this.pushPcm(count);
      for (let i = 0; i < emitted; i++) frames.push(this.readFrame(i));
    }
    if (!pcm.length) this.pushPcm(0);
    return frames;
  }

  flush({ partialTick } = {}) {
    const emitted = this.flushPcm(partialTick);
    return Array.from({ length: emitted }, (_, i) => this.readFrame(i));
  }

  reset({ preserveCmvn = false } = {}) {
    this[call]("stream_reset", preserveCmvn);
    this.#count = 0;
  }

  dispose() {
    if (this.disposed) return;
    this.#api.stream_destroy(this.#handle);
    this.#handle = 0;
  }

  [Symbol.dispose]() {
    this.dispose();
  }

  [call](operation, a, b, c, d) {
    if (this.disposed) throw new Error("Pyoko stream has been disposed");
    const status = this.#api[operation](this.#handle, a, b, c, d);
    if (status < 0) throw controlError(status);
    return status;
  }

  sample(seconds, frame = this.#create()) {
    this.#syncViews();
    if (!Number.isFinite(seconds)) throw new RangeError("Pyoko frame time must be finite");
    return this.#samplePair(this.#pairWords, this.#pairFloats, seconds, frame);
  }
}

class Character extends Stream {
  #tuning;

  constructor(api, handle, sampleRate, tuning) {
    super(api, handle, sampleRate, false);
    this.configure(tuning);
  }

  setDialogue(mode, tick) {
    this[call]("character_event", resolveEnum(mode, DialogueEvent, "dialogue"), resolveTick(tick));
  }

  setPartnerSpeaking(speaking, tick) {
    this[call](
      "character_event",
      speaking ? DialogueEvent.partnerStarted : DialogueEvent.partnerStopped,
      resolveTick(tick),
    );
  }

  setEmotion(emotion, tick) {
    const { warmth, tension, surprise } = encodeEmotion(emotion);
    this[call]("character_emotion", warmth, tension, surprise, resolveTick(tick));
  }

  configure(options) {
    const settings = resolveSettings({ ...this.#tuning, ...options });
    this[call]("character_configure", settings.inputGain, settings.mouthSmoothing);
    this.#tuning = settings;
  }
}

class Animator {
  #api;
  #handle;
  #buffer;
  #input;
  #words;
  #floats;

  constructor(api, handle) {
    this.#api = api;
    this.#handle = handle;
  }

  #check() {
    if (this.disposed) throw new Error("Pyoko animator has been disposed");
  }

  #syncViews() {
    this.#check();
    const buffer = this.#api.memory.buffer;
    if (this.#buffer === buffer) return;
    const pointer = this.#api.animator_pair_ptr(this.#handle);
    this.#input = new Float32Array(
      buffer,
      this.#api.animator_input_ptr(this.#handle),
      LIP_SYNC_WORDS - 2,
    );
    this.#words = new Int32Array(buffer, pointer, PAIR_WORDS);
    this.#floats = new Float32Array(buffer, pointer, PAIR_WORDS);
    this.#buffer = buffer;
  }

  get disposed() {
    return this.#handle === 0;
  }

  step(lipSync, frame = createFrame()) {
    this.#syncViews();
    if (lipSync.vowels?.length !== 5) throw new TypeError("Pyoko expects five vowel activations");
    const tick = lipSync.tick ?? 0;
    if (!Number.isSafeInteger(tick) || tick < 0) {
      throw new RangeError("Pyoko lip sync tick must be a nonnegative safe integer");
    }
    this.#input.set(lipSync.vowels, 0);
    this.#input[5] = lipSync.voice;
    this.#input[6] = lipSync.closure;
    this.#input[7] = lipSync.accent;
    this.#input[8] = lipSync.breath;
    this.#input[9] = lipSync.level;
    this.#api.animator_step(this.#handle, tick >>> 0, Math.floor(tick / 0x100000000));
    return writeFrameWordSlice(this.#words, this.#floats, FRAME_WORDS, frame);
  }

  sample(seconds, frame = createFrame()) {
    this.#syncViews();
    if (!Number.isFinite(seconds)) throw new RangeError("Pyoko frame time must be finite");
    return writePairToFrame(this.#words, this.#floats, seconds, frame);
  }

  setDialogue(mode) {
    this.#check();
    this.#api.animator_event(this.#handle, resolveEnum(mode, DialogueEvent, "dialogue"));
  }

  setPartnerSpeaking(speaking) {
    this.#check();
    this.#api.animator_event(
      this.#handle,
      speaking ? DialogueEvent.partnerStarted : DialogueEvent.partnerStopped,
    );
  }

  setEmotion(emotion) {
    this.#check();
    const { warmth, tension, surprise } = encodeEmotion(emotion);
    this.#api.animator_emotion(this.#handle, warmth, tension, surprise);
  }

  reset() {
    this.#check();
    this.#api.animator_reset(this.#handle);
  }

  dispose() {
    if (this.disposed) return;
    this.#api.animator_destroy(this.#handle);
    this.#handle = 0;
  }

  [Symbol.dispose]() {
    this.dispose();
  }
}

export function createLipSync(wasm, options) {
  const api = apiFor(wasm);
  return new Stream(api, createHandle(api, options), options.sampleRate, true);
}

export function createCharacter(wasm, options) {
  const { persona = "balanced", tuning } = options;
  const settings = resolveSettings(tuning);
  const api = apiFor(wasm);
  const handle = createHandle(api, options, resolveEnum(persona, Persona, "persona"));
  return new Character(api, handle, options.sampleRate, settings);
}

export function createAnimator(wasm, { persona = "balanced" } = {}) {
  const api = apiFor(wasm);
  return new Animator(api, api.animator_create(resolveEnum(persona, Persona, "persona")));
}

function analyze(wasm, pcm, options, create) {
  const stream = create(wasm, options);
  try {
    const frames = stream.push(pcm);
    frames.push(...stream.flush({ partialTick: options.partialTick ?? "pad" }));
    return frames;
  } finally {
    stream.dispose();
  }
}

export function analyzeLipSync(wasm, pcm, options) {
  return analyze(wasm, pcm, options, createLipSync);
}

export function analyzeCharacter(wasm, pcm, options) {
  return analyze(wasm, pcm, options, createCharacter);
}
