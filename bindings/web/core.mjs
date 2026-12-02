// @ts-self-types="./core.d.mts"
import {
  controlError,
  createAnimatorFrame,
  createFrame,
  DialogueMode,
  encodeEmotion,
  Frontend,
  Persona,
  PROTOCOL_VERSION,
  resolveEnum,
  resolveFlushMode,
  resolveInputGain,
  resolveMouthSmoothing,
  resolveTick,
  validateSampleRate,
  WORKLET_LAYOUT,
  writeAnimatorPair,
  writeAnimatorWordSlice,
  writeFramePair,
  writeFrameWordSlice,
} from "./protocol.mjs";

export { createAnimatorFrame, createFrame, Parameters } from "./protocol.mjs";
export { LIVE2D_PROFILE, Profile, VRM0_PROFILE, VRM1_PROFILE } from "./retargeter.mjs";

const { FRAME_WORDS, BATCH_CAPACITY, CAPACITY, ANIMATOR_FRAME_WORDS, ANIMATOR_PAIR_WORDS } =
  WORKLET_LAYOUT;

function apiFor(wasm) {
  const instance = wasm instanceof WebAssembly.Module ? new WebAssembly.Instance(wasm) : wasm;
  const api = instance?.exports;
  if (api?.protocol_version?.() !== PROTOCOL_VERSION) {
    throw new Error("Incompatible Pyoko WASM protocol");
  }
  return api;
}

function createHandle(api, { sampleRate, frontend = "micro", weights }) {
  validateSampleRate(sampleRate);
  const estimator = resolveEnum(frontend, Frontend, "frontend");
  if (weights === undefined) {
    const handle = api.lip_sync_create(sampleRate, estimator);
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
    const handle = api.lip_sync_create_with_weights(sampleRate, ptr, bytes.length);
    if (!handle) throw new Error("Invalid PYKO weights payload");
    return handle;
  } finally {
    api.wasm_free(ptr, bytes.length);
  }
}

class LipSync {
  #api;
  #handle;
  #sampleRate;
  #lookahead;
  #buffer;
  #pcm;
  #pairWords;
  #pairFloats;
  #batchWords;
  #batchFloats;
  #count = 0;

  constructor(api, handle, inputGain) {
    this.#api = api;
    this.#handle = handle;
    this.#sampleRate = api.stream_sample_rate(handle);
    this.#lookahead = api.stream_lookahead_ticks(handle);
    this.#call("stream_set_input_gain", inputGain);
  }

  get sampleRate() {
    return this.#sampleRate;
  }

  get lookaheadTicks() {
    return this.#lookahead;
  }

  get frameWords() {
    return FRAME_WORDS;
  }

  get disposed() {
    return this.#handle === 0;
  }

  #check() {
    if (this.disposed) throw new Error("Pyoko stream has been disposed");
  }

  #syncViews() {
    this.#check();
    const api = this.#api;
    const buffer = api.memory.buffer;
    if (this.#buffer === buffer) return;
    const pair = api.stream_pair_ptr(this.#handle);
    const batch = api.stream_batch_ptr(this.#handle);
    this.#pcm = new Float32Array(buffer, api.stream_pcm_ptr(this.#handle), CAPACITY);
    this.#pairWords = new Int32Array(buffer, pair, 2 * FRAME_WORDS);
    this.#pairFloats = new Float32Array(buffer, pair, 2 * FRAME_WORDS);
    this.#batchWords = new Int32Array(buffer, batch, BATCH_CAPACITY * FRAME_WORDS);
    this.#batchFloats = new Float32Array(buffer, batch, BATCH_CAPACITY * FRAME_WORDS);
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
    return this.#count = this.#call("stream_push", count);
  }

  flushPcm(flushMode) {
    return this.#count = this.#call("stream_flush", resolveFlushMode(flushMode));
  }

  readFrame(index, frame = createFrame()) {
    this.#syncViews();
    if (!Number.isInteger(index) || index < 0 || index >= this.#count) {
      throw new RangeError("Pyoko frame index outside the current batch");
    }
    return writeFrameWordSlice(this.#batchWords, this.#batchFloats, index * FRAME_WORDS, frame);
  }

  read(frame = createFrame()) {
    this.#syncViews();
    return writeFrameWordSlice(this.#pairWords, this.#pairFloats, FRAME_WORDS, frame);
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

  flush({ flushMode } = {}) {
    const emitted = this.flushPcm(flushMode);
    return Array.from({ length: emitted }, (_, i) => this.readFrame(i));
  }

  reset({ preserveCmvn = false } = {}) {
    this.#call("stream_reset", preserveCmvn);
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

  #call(operation, value) {
    this.#check();
    const status = this.#api[operation](this.#handle, value);
    if (status < 0) throw new Error("Invalid Pyoko stream operation");
    return status;
  }

  configure({ inputGain } = {}) {
    this.#check();
    if (inputGain === undefined) return;
    this.#call("stream_set_input_gain", resolveInputGain(inputGain));
  }

  sample(seconds, frame = createFrame()) {
    this.#syncViews();
    if (!Number.isFinite(seconds)) throw new RangeError("Pyoko frame time must be finite");
    return writeFramePair(this.#pairWords, this.#pairFloats, seconds, frame);
  }
}

class Animator {
  #api;
  #handle;
  #buffer;
  #input;
  #words;
  #floats;

  constructor(api, handle, mouthSmoothing) {
    this.#api = api;
    this.#handle = handle;
    this.#call("animator_set_mouth_smoothing", mouthSmoothing);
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
      FRAME_WORDS - 2,
    );
    this.#words = new Int32Array(buffer, pointer, ANIMATOR_PAIR_WORDS);
    this.#floats = new Float32Array(buffer, pointer, ANIMATOR_PAIR_WORDS);
    this.#buffer = buffer;
  }

  get disposed() {
    return this.#handle === 0;
  }

  step(lipSync, frame = createAnimatorFrame()) {
    this.#syncViews();
    if (lipSync.vowels?.length !== 5) throw new TypeError("Pyoko expects five vowel activations");
    const tick = lipSync.tick ?? 0;
    if (!Number.isSafeInteger(tick) || tick < 0) {
      throw new RangeError("Pyoko lip sync tick must be a nonnegative safe integer");
    }
    // A stamped tick of zero is the worklet snapshot before its first frame.
    if (lipSync.tick !== 0) {
      this.#input.set(lipSync.vowels, 0);
      this.#input[5] = lipSync.voice;
      this.#input[6] = lipSync.closure;
      this.#input[7] = lipSync.accent;
      this.#input[8] = lipSync.breath;
      this.#input[9] = lipSync.level;
      this.#api.animator_step(this.#handle, tick >>> 0, Math.floor(tick / 0x100000000));
    }
    return this.read(frame);
  }

  read(frame = createAnimatorFrame()) {
    this.#syncViews();
    return writeAnimatorWordSlice(this.#words, this.#floats, ANIMATOR_FRAME_WORDS, frame);
  }

  sample(seconds, frame = createAnimatorFrame()) {
    this.#syncViews();
    if (!Number.isFinite(seconds)) throw new RangeError("Pyoko frame time must be finite");
    return writeAnimatorPair(this.#words, this.#floats, seconds, frame);
  }

  #call(operation, ...args) {
    this.#check();
    const status = this.#api[operation](this.#handle, ...args);
    if (status < 0) throw controlError(status);
  }

  setDialogue(mode, tick) {
    this.#call(
      "animator_set_dialogue",
      resolveEnum(mode, DialogueMode, "dialogue mode"),
      resolveTick(tick),
    );
  }

  setPartnerSpeaking(speaking, tick) {
    this.#call("animator_set_partner_speaking", Boolean(speaking), resolveTick(tick));
  }

  setEmotion(emotion, tick) {
    const { warmth, tension, surprise } = encodeEmotion(emotion);
    this.#call("animator_set_emotion", warmth, tension, surprise, resolveTick(tick));
  }

  configure({ mouthSmoothing } = {}) {
    this.#check();
    if (mouthSmoothing === undefined) return;
    this.#call("animator_set_mouth_smoothing", resolveMouthSmoothing(mouthSmoothing));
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
  const gain = resolveInputGain(options.inputGain);
  const api = apiFor(wasm);
  return new LipSync(api, createHandle(api, options), gain);
}

export function createAnimator(wasm, { persona = "balanced", mouthSmoothing } = {}) {
  const smoothing = resolveMouthSmoothing(mouthSmoothing);
  const api = apiFor(wasm);
  const handle = api.animator_create(resolveEnum(persona, Persona, "persona"));
  return new Animator(api, handle, smoothing);
}

export function analyzeAudio(wasm, pcm, options) {
  const stream = createLipSync(wasm, options);
  try {
    const frames = stream.push(pcm);
    frames.push(...stream.flush({ flushMode: options.flushMode }));
    return frames;
  } finally {
    stream.dispose();
  }
}
