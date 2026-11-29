import {
  clampUnit,
  createFrameView,
  Dialogue,
  DialogueEvent,
  DialogueNames,
  Frontend,
  Mouth,
  MouthNames,
  Parameters,
  Persona,
  resolveEnum,
  resolveTracks,
  Tracks,
  WORKLET_LAYOUT,
  writeFrameWordSlice,
  writePairToFrame,
} from "./protocol.mjs";
import {
  createRetargeter,
  LIVE2D_PROFILE,
  ProfileRetargeter,
  VRM0_PROFILE,
  VRM1_PROFILE,
  VRM_PROFILE,
} from "./retargeter.mjs";

export {
  createRetargeter,
  Dialogue,
  DialogueEvent,
  DialogueNames,
  Frontend,
  LIVE2D_PROFILE,
  Mouth,
  MouthNames,
  Parameters,
  Persona,
  ProfileRetargeter,
  Tracks,
  VRM0_PROFILE,
  VRM1_PROFILE,
  VRM_PROFILE,
};

const {
  FRAME_WORDS,
  PAIR_WORDS,
  PAIR_START,
  ORIGIN_WORD,
  STARTED_WORD,
  CAPACITY,
} = WORKLET_LAYOUT;

const DEFAULT_WASM_URL = new URL("./pyoko.wasm", import.meta.url);
const DEFAULT_WORKLET_URL = new URL("./pyoko-worklet.mjs", import.meta.url);

const moduleCache = new Map();

/** Fetch and compile `pyoko.wasm` cleanly with URL-keyed deduplication. */
export function loadPyokoWasm(source = DEFAULT_WASM_URL) {
  if (source instanceof WebAssembly.Module) return Promise.resolve(source);
  if (source instanceof ArrayBuffer || ArrayBuffer.isView(source)) {
    return WebAssembly.compile(source);
  }
  const key = source instanceof URL ? source.href : typeof source === "string" ? source : null;
  if (key && moduleCache.has(key)) return moduleCache.get(key);

  const task = (async () => {
    const response = source instanceof Response ? source : await fetch(source);
    if (!response.ok) throw new Error(`Could not fetch Pyoko WASM (${response.status})`);
    if (
      typeof WebAssembly.compileStreaming === "function"
      && response.headers?.get("content-type")?.includes("application/wasm")
    ) {
      return WebAssembly.compileStreaming(response);
    }
    return WebAssembly.compile(await response.arrayBuffer());
  })();
  if (key) {
    moduleCache.set(key, task);
    task.catch(() => moduleCache.delete(key));
  }
  return task;
}

async function resolveWeights(weights) {
  if (!weights) return null;
  if (weights instanceof Uint8Array) return weights;
  if (weights instanceof ArrayBuffer) return new Uint8Array(weights);
  if (ArrayBuffer.isView(weights)) {
    return new Uint8Array(weights.buffer, weights.byteOffset, weights.byteLength);
  }
  const response = await fetch(weights);
  if (!response.ok) throw new Error(`Could not fetch Pyoko weights (${response.status})`);
  return new Uint8Array(await response.arrayBuffer());
}

function validateSampleRate(rate) {
  if (!Number.isFinite(rate) || rate < 8_000 || rate > 192_000) {
    throw new RangeError(`Pyoko supports 8,000–192,000 Hz audio (got ${rate})`);
  }
}

function createWasmEngineHandle(api, { sampleRate, frontend, persona, weightsBytes }) {
  const frontendId = resolveEnum(frontend, Frontend, "frontend");
  const personaId = resolveEnum(persona, Persona, "persona");
  if (!weightsBytes) {
    return api.engine_create(sampleRate, frontendId, personaId);
  }
  const ptr = api.wasm_alloc(weightsBytes.length);
  if (!ptr) throw new Error("Failed to allocate WASM staging buffer for model weights");
  try {
    new Uint8Array(api.memory.buffer, ptr, weightsBytes.length).set(weightsBytes);
    return api.engine_create_with_weights(sampleRate, ptr, weightsBytes.length, personaId);
  } finally {
    api.wasm_free(ptr, weightsBytes.length);
  }
}

function awaitWorkletReady(node) {
  return new Promise((resolve, reject) => {
    let settled = false;
    const finish = (fn, value) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      node.onprocessorerror = null;
      node.port.onmessage = null;
      fn(value);
    };
    const timer = setTimeout(
      () => finish(reject, new Error("Timed out waiting for Pyoko AudioWorklet initialization")),
      2000,
    );
    node.onprocessorerror = (ev) =>
      finish(
        reject,
        new Error(ev?.message ?? "Pyoko AudioWorklet processor initialization failed"),
      );
    node.port.onmessage = ({ data }) => {
      if (data?.kind === "ready") finish(resolve);
      else if (data?.kind === "error") {
        finish(reject, new Error(data.message ?? "Pyoko AudioWorklet initialization failed"));
      }
    };
  });
}

/**
 * Real-time Web Audio worklet engine extending `EventTarget`.
 * Emits `mouthchange`, `dialoguechange`, and `blink` events on discrete transitions while
 * providing lock-free interpolated sampling for `requestAnimationFrame` render loops.
 */
export class PyokoEngine extends EventTarget {
  #context;
  #node;
  #transport;
  #mailbox;
  #staging;
  #pair;
  #values;
  #portOriginLow = 0;
  #portOriginHigh = 0;
  #portStarted = false;
  #resolveDispose = null;
  #disposePromise = null;
  #profile = null;
  #ownedNodes = [];
  #silentSink = null;
  #frameView = createFrameView();

  constructor({ context, node, mailbox, initialProfile }) {
    super();
    this.#context = context;
    this.#node = node;
    this.#mailbox = mailbox;
    this.#transport = mailbox ? "sab" : "port";
    this.#staging = new Int32Array(PAIR_WORDS);
    this.#pair = new Int32Array(PAIR_WORDS);
    this.#values = new Float32Array(this.#pair.buffer);
    if (initialProfile !== undefined) {
      this.#profile = createRetargeter(initialProfile);
    }

    node.port.onmessage = ({ data }) => {
      if (!data) return;
      if (data.kind === "frames") {
        this.#pair.set(data.words.subarray(0, PAIR_WORDS));
        this.#portOriginLow = data.words[PAIR_WORDS];
        this.#portOriginHigh = data.words[PAIR_WORDS + 1];
        this.#portStarted = true;
      } else if (data.kind === "state") {
        const { tick, mouth, eyesClosed, dialogue, mouthChanged, eyesChanged, dialogueChanged } =
          data;
        if (mouthChanged) {
          this.dispatchEvent(new CustomEvent("mouthchange", {
            detail: { tick, mouth, mouthName: MouthNames[mouth] ?? "closed" },
          }));
        }
        if (dialogueChanged) {
          this.dispatchEvent(new CustomEvent("dialoguechange", {
            detail: { tick, dialogue, dialogueName: DialogueNames[dialogue] ?? "listening" },
          }));
        }
        if (eyesChanged) {
          this.dispatchEvent(new CustomEvent("blink", {
            detail: { tick, eyesClosed },
          }));
        }
      } else if (data.kind === "disposed" && this.#resolveDispose) {
        this.#resolveDispose();
        this.#resolveDispose = null;
      }
    };
  }

  get node() {
    return this.#node;
  }

  get transport() {
    return this.#transport;
  }

  get profile() {
    return this.#profile;
  }

  get disposed() {
    return this.#disposePromise !== null;
  }

  on(type, listener, options) {
    this.addEventListener(type, listener, options);
    return () => this.removeEventListener(type, listener, options);
  }

  createProfile(spec = "live2d") {
    return createRetargeter(spec);
  }

  useProfile(spec = "live2d") {
    const next = createRetargeter(spec);
    this.#profile?.dispose();
    this.#profile = next;
    return next;
  }

  connect(input, destination) {
    this.#ensureActive();
    if (typeof MediaStream !== "undefined" && input instanceof MediaStream) {
      const source = this.#context.createMediaStreamSource(input);
      this.#ownedNodes.push(source);
      source.connect(this.#node);
    } else if (input && typeof input.connect === "function") {
      input.connect(this.#node);
    } else {
      throw new TypeError("Expected an AudioNode or MediaStream");
    }
    if (destination) {
      this.#node.connect(destination);
    } else if (this.#context.destination && typeof this.#context.createGain === "function") {
      if (!this.#silentSink) {
        const sink = this.#context.createGain();
        sink.gain.value = 0;
        sink.connect(this.#context.destination);
        this.#node.connect(sink);
        this.#ownedNodes.push(sink);
        this.#silentSink = sink;
      }
    }
    return this;
  }

  event(event) {
    this.#ensureActive();
    this.#node.port.postMessage({
      kind: "event",
      event: resolveEnum(event, DialogueEvent, "event"),
    });
  }

  speak() {
    this.event(DialogueEvent.speak);
  }

  listen() {
    this.event(DialogueEvent.listen);
  }

  think() {
    this.event(DialogueEvent.think);
  }

  interrupt() {
    this.event(DialogueEvent.interrupt);
  }

  automatic() {
    this.event(DialogueEvent.automatic);
  }

  partner(speaking = true) {
    this.event(speaking ? DialogueEvent.partnerStarted : DialogueEvent.partnerStopped);
  }

  setEmotion({ warmth = 0, tension = 0, surprise = 0 } = {}) {
    this.#ensureActive();
    this.#node.port.postMessage({
      kind: "emotion",
      warmth: clampUnit(warmth),
      tension: clampUnit(tension),
      surprise: clampUnit(surprise),
    });
  }

  sample(audioRelativeSeconds, outFrame = this.#frameView) {
    return this.#pullFrames(audioRelativeSeconds, outFrame);
  }

  snapshot(audioRelativeSeconds) {
    return this.#pullFrames(audioRelativeSeconds, createFrameView());
  }

  sampleProfile(tracks = Tracks.all, audioRelativeSeconds, out) {
    const profile = this.#requireProfile();
    return profile.apply(this.sample(audioRelativeSeconds), resolveTracks(tracks), out);
  }

  applyProfile(visitor, tracks = Tracks.all, audioRelativeSeconds) {
    const profile = this.#requireProfile();
    profile.applyEach(this.sample(audioRelativeSeconds), visitor, resolveTracks(tracks));
  }

  dispose() {
    if (this.#disposePromise) return this.#disposePromise;
    if (this.#context?.state === "closed") {
      this.#disposePromise = Promise.resolve();
      this.#cleanup();
      return this.#disposePromise;
    }
    this.#disposePromise = new Promise((resolve) => {
      const timer = setTimeout(() => {
        this.#resolveDispose = null;
        resolve();
      }, 250);
      this.#resolveDispose = () => {
        clearTimeout(timer);
        resolve();
      };
      this.#node.port.postMessage({ kind: "dispose" });
    }).finally(() => this.#cleanup());
    return this.#disposePromise;
  }

  [Symbol.asyncDispose]() {
    return this.dispose();
  }

  #cleanup() {
    for (const owned of this.#ownedNodes) {
      owned.disconnect();
    }
    this.#ownedNodes.length = 0;
    this.#silentSink = null;
    this.#node.disconnect();
    this.#profile?.dispose();
    this.#profile = null;
  }

  #ensureActive() {
    if (this.#disposePromise) throw new Error("Pyoko engine has been disposed");
  }

  #requireProfile() {
    if (!this.#profile) {
      throw new Error("No profile attached to Pyoko engine; pass `profile` or call `useProfile`");
    }
    return this.#profile;
  }

  #pullFrames(audioRelativeSeconds, targetFrame) {
    if (this.#mailbox) {
      for (let attempt = 0; attempt < 3; attempt++) {
        const sequence = Atomics.load(this.#mailbox, 0);
        if (sequence & 1) continue;
        for (let i = 0; i < PAIR_WORDS; i++) {
          this.#staging[i] = Atomics.load(this.#mailbox, PAIR_START + i);
        }
        if (Atomics.load(this.#mailbox, 0) === sequence) {
          this.#pair.set(this.#staging);
          break;
        }
      }
      if (audioRelativeSeconds === undefined) {
        const started = Atomics.load(this.#mailbox, STARTED_WORD);
        const origin = started
          ? (Atomics.load(this.#mailbox, ORIGIN_WORD) >>> 0)
            + (Atomics.load(this.#mailbox, ORIGIN_WORD + 1) >>> 0) * 0x100000000
          : 0;
        audioRelativeSeconds = started
          ? Math.max(0, this.#context.currentTime - origin / this.#context.sampleRate - 0.01)
          : 0;
      }
    } else if (audioRelativeSeconds === undefined) {
      const origin = this.#portStarted
        ? (this.#portOriginLow >>> 0) + (this.#portOriginHigh >>> 0) * 0x100000000
        : 0;
      audioRelativeSeconds = this.#portStarted
        ? Math.max(0, this.#context.currentTime - origin / this.#context.sampleRate - 0.01)
        : 0;
    }
    return writePairToFrame(this.#pair, this.#values, audioRelativeSeconds, targetFrame);
  }
}

/**
 * Offline / TTS batch PCM analyzer backed by standalone `pyoko.wasm`.
 */
export class OfflineAnalyzer {
  #api;
  #handle;
  #sampleRate;
  #outPtr;
  #outCapFrames;
  #pcmPtr;

  constructor(api, handle, sampleRate) {
    this.#api = api;
    this.#handle = handle;
    this.#sampleRate = sampleRate;
    this.#outCapFrames = Math.ceil((CAPACITY * 100) / sampleRate) + 16;
    this.#outPtr = api.wasm_alloc(this.#outCapFrames * FRAME_WORDS * Int32Array.BYTES_PER_ELEMENT);
    if (!this.#outPtr) {
      api.engine_destroy(handle);
      throw new Error("Failed to allocate offline WASM frame drain buffer");
    }
    this.#pcmPtr = api.engine_pcm_ptr(handle);
  }

  get sampleRate() {
    return this.#sampleRate;
  }

  get disposed() {
    return this.#handle === 0;
  }

  event(event) {
    this.#ensureActive();
    if (this.#api.engine_event(this.#handle, resolveEnum(event, DialogueEvent, "event")) !== 0) {
      throw new Error("Pyoko offline event failed");
    }
  }

  speak() {
    this.event(DialogueEvent.speak);
  }

  listen() {
    this.event(DialogueEvent.listen);
  }

  think() {
    this.event(DialogueEvent.think);
  }

  interrupt() {
    this.event(DialogueEvent.interrupt);
  }

  automatic() {
    this.event(DialogueEvent.automatic);
  }

  partner(speaking = true) {
    this.event(speaking ? DialogueEvent.partnerStarted : DialogueEvent.partnerStopped);
  }

  setEmotion({ warmth = 0, tension = 0, surprise = 0 } = {}) {
    this.#ensureActive();
    this.#api.engine_emotion(
      this.#handle,
      clampUnit(warmth),
      clampUnit(tension),
      clampUnit(surprise),
    );
  }

  push(pcm, emit) {
    this.#ensureActive();
    const samples = pcm instanceof Float32Array ? pcm : new Float32Array(pcm);
    const collected = emit ? null : [];
    const sink = emit ?? ((frame) => collected.push(frame));
    for (let offset = 0; offset < samples.length; offset += CAPACITY) {
      const count = Math.min(CAPACITY, samples.length - offset);
      const buffer = this.#api.memory.buffer;
      const pcmView = new Float32Array(buffer, this.#pcmPtr, CAPACITY);
      if (offset === 0 && samples.length <= CAPACITY) {
        pcmView.set(samples);
      } else {
        pcmView.set(samples.subarray(offset, offset + count));
      }
      const emitted = this.#api.engine_push_batch(
        this.#handle,
        count,
        this.#outPtr,
        this.#outCapFrames,
      );
      if (emitted < 0) throw new Error("Pyoko offline push failed");
      this.#drain(emitted, sink);
    }
    return collected ?? [];
  }

  flush(emit) {
    this.#ensureActive();
    const collected = emit ? null : [];
    const sink = emit ?? ((frame) => collected.push(frame));
    const emitted = this.#api.engine_flush_batch(
      this.#handle,
      this.#outPtr,
      this.#outCapFrames,
    );
    if (emitted < 0) throw new Error("Pyoko offline flush failed");
    this.#drain(emitted, sink);
    return collected ?? [];
  }

  analyze(pcmOrAudioBuffer) {
    this.#ensureActive();
    let mono;
    if (
      pcmOrAudioBuffer instanceof Float32Array || Array.isArray(pcmOrAudioBuffer)
      || ArrayBuffer.isView(pcmOrAudioBuffer)
    ) {
      mono = pcmOrAudioBuffer instanceof Float32Array
        ? pcmOrAudioBuffer
        : new Float32Array(pcmOrAudioBuffer);
    } else if (
      pcmOrAudioBuffer
      && typeof pcmOrAudioBuffer.numberOfChannels === "number"
      && typeof pcmOrAudioBuffer.getChannelData === "function"
    ) {
      const channels = pcmOrAudioBuffer.numberOfChannels;
      if (channels === 1) {
        mono = pcmOrAudioBuffer.getChannelData(0);
      } else {
        mono = new Float32Array(pcmOrAudioBuffer.length);
        for (let c = 0; c < channels; c++) {
          const data = pcmOrAudioBuffer.getChannelData(c);
          for (let i = 0; i < mono.length; i++) mono[i] += data[i];
        }
        const inv = 1 / channels;
        for (let i = 0; i < mono.length; i++) mono[i] *= inv;
      }
    } else {
      throw new TypeError("analyze expects a Float32Array or Web Audio AudioBuffer");
    }
    const frames = [];
    this.push(mono, (frame) => frames.push(frame));
    this.flush((frame) => frames.push(frame));
    return frames;
  }

  dispose() {
    if (!this.#handle) return;
    this.#api.wasm_free(
      this.#outPtr,
      this.#outCapFrames * FRAME_WORDS * Int32Array.BYTES_PER_ELEMENT,
    );
    this.#api.engine_destroy(this.#handle);
    this.#handle = 0;
    this.#outPtr = 0;
    this.#pcmPtr = 0;
  }

  [Symbol.dispose]() {
    this.dispose();
  }

  #ensureActive() {
    if (!this.#handle) throw new Error("Pyoko offline analyzer has been disposed");
  }

  #drain(count, sink) {
    if (count === 0) return;
    const buffer = this.#api.memory.buffer;
    const byteLen = count * FRAME_WORDS * Int32Array.BYTES_PER_ELEMENT;
    const words = new Int32Array(buffer, this.#outPtr, byteLen / 4);
    const floats = new Float32Array(buffer, this.#outPtr, byteLen / 4);
    for (let i = 0; i < count; i++) {
      sink(writeFrameWordSlice(words, floats, i * FRAME_WORDS, createFrameView()));
    }
  }
}

/** Instantiate Pyoko's real-time AudioWorklet engine on `context`. */
export async function createPyoko(context, {
  wasm = DEFAULT_WASM_URL,
  workletUrl = DEFAULT_WORKLET_URL,
  frontend = "micro",
  persona = "balanced",
  weights,
  profile,
  passthrough = true,
} = {}) {
  if (!context || context.state === "closed") {
    throw new Error("Cannot create Pyoko on a missing or closed AudioContext");
  }
  const rate = context.sampleRate;
  validateSampleRate(rate);
  const frontendId = resolveEnum(frontend, Frontend, "frontend");
  const personaId = resolveEnum(persona, Persona, "persona");
  const [module, weightsBytes] = await Promise.all([
    loadPyokoWasm(wasm),
    resolveWeights(weights),
    context.audioWorklet.addModule(workletUrl),
  ]);

  const useSab = typeof SharedArrayBuffer !== "undefined";
  const shared = useSab
    ? new SharedArrayBuffer((STARTED_WORD + 1) * Int32Array.BYTES_PER_ELEMENT)
    : null;
  const mailbox = shared ? new Int32Array(shared) : null;
  const processorWeights = weightsBytes ? weightsBytes.slice() : undefined;

  const node = new AudioWorkletNode(context, "pyoko", {
    channelCount: 1,
    channelCountMode: "explicit",
    outputChannelCount: [1],
    processorOptions: {
      module,
      weightsBytes: processorWeights,
      mailbox: shared,
      frontend: frontendId,
      persona: personaId,
      passthrough,
    },
  });

  try {
    await awaitWorkletReady(node);
  } catch (err) {
    node.disconnect();
    throw err;
  }

  return new PyokoEngine({ context, node, mailbox, initialProfile: profile });
}

/** Instantiate an offline / TTS batch lip-sync analyzer backed by `pyoko.wasm`. */
export async function createOfflineAnalyzer({
  wasm = DEFAULT_WASM_URL,
  sampleRate = 16_000,
  frontend = "micro",
  persona = "balanced",
  weights,
} = {}) {
  validateSampleRate(sampleRate);
  const [module, weightsBytes] = await Promise.all([
    loadPyokoWasm(wasm),
    resolveWeights(weights),
  ]);
  const instance = await WebAssembly.instantiate(module);
  const api = instance.exports;
  const handle = createWasmEngineHandle(api, { sampleRate, frontend, persona, weightsBytes });
  if (!handle) {
    throw new Error(
      weightsBytes
        ? "Invalid Pyoko sample rate, persona, or PYKO weights payload"
        : "Invalid Pyoko sample rate, frontend, or persona (or weights not bundled in WASM)",
    );
  }
  return new OfflineAnalyzer(api, handle, sampleRate);
}
