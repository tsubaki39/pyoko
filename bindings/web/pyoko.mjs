import {
  clampUnit,
  createFrame,
  DialogueEvent,
  DialogueNames,
  Frontend,
  MouthNames,
  Persona,
  PROTOCOL_VERSION,
  resolveEnum,
  WORKLET_LAYOUT,
  writeFrameWordSlice,
  writePairToFrame,
} from "./protocol.mjs";

export { createFrame, Parameters } from "./protocol.mjs";
export { LIVE2D_PROFILE, Profile, VRM0_PROFILE, VRM1_PROFILE } from "./retargeter.mjs";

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
export function loadWasm(source = DEFAULT_WASM_URL) {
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
  if (!Number.isInteger(rate) || rate < 8_000 || rate > 192_000) {
    throw new RangeError(`Pyoko supports 8,000–192,000 Hz audio (got ${rate})`);
  }
}

function createWasmEngineHandle(api, { sampleRate, frontend, persona, weightsBytes }) {
  if (!weightsBytes) {
    return api.engine_create(sampleRate, frontend, persona);
  }
  const ptr = api.wasm_alloc(weightsBytes.length);
  if (!ptr) throw new Error("Failed to allocate WASM staging buffer for model weights");
  try {
    new Uint8Array(api.memory.buffer, ptr, weightsBytes.length).set(weightsBytes);
    return api.engine_create_with_weights(sampleRate, ptr, weightsBytes.length, persona);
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
      if (data?.kind === "ready") {
        if (data.protocolVersion !== PROTOCOL_VERSION) {
          finish(reject, new Error("Incompatible Pyoko AudioWorklet protocol"));
        } else {
          finish(resolve, data.lookaheadTicks);
        }
      } else if (data?.kind === "error") {
        finish(reject, new Error(data.message ?? "Pyoko AudioWorklet initialization failed"));
      }
    };
  });
}

function resolveSettings({ inputGain = 1, mouthSmoothing = 0 } = {}) {
  if (!Number.isFinite(inputGain) || inputGain < 0 || inputGain > 16) {
    throw new RangeError("Pyoko inputGain must be between 0 and 16");
  }
  if (!Number.isFinite(mouthSmoothing) || mouthSmoothing < 0 || mouthSmoothing > 1) {
    throw new RangeError("Pyoko mouthSmoothing must be between 0 and 1 seconds");
  }
  return { inputGain, mouthSmoothing };
}

function encodeEmotion({ warmth = 0, tension = 0, surprise = 0 } = {}) {
  return { warmth: clampUnit(warmth), tension: clampUnit(tension), surprise: clampUnit(surprise) };
}

function resolveTick(tick) {
  if (tick === undefined) return 0;
  if (!Number.isSafeInteger(tick) || tick < 1) {
    throw new RangeError("Pyoko control tick must be a positive safe integer");
  }
  return tick;
}

function padPartialTick({ partialTick = "pad" } = {}) {
  if (partialTick === "pad") return true;
  if (partialTick === "discard") return false;
  throw new RangeError("Pyoko partialTick must be 'pad' or 'discard'");
}

function controlError(status) {
  switch (status) {
    case -2:
      return Object.assign(new RangeError("The Pyoko control tick has already been emitted"), {
        code: "late",
      });
    case -3:
      return Object.assign(new Error("The Pyoko stream control queue is full"), {
        code: "queue-full",
      });
    case -4:
      return Object.assign(new Error("The Pyoko stream has finished"), { code: "finished" });
    default:
      return Object.assign(new Error("Invalid Pyoko stream control"), { code: "invalid" });
  }
}

async function resolveEngineOptions({ frontend = "micro", persona = "balanced", weights } = {}) {
  const frontendId = resolveEnum(frontend, Frontend, "frontend");
  const personaId = resolveEnum(persona, Persona, "persona");
  if (weights !== undefined && frontendId !== Frontend.micro) {
    throw new RangeError("Pyoko model weights require the micro frontend");
  }
  return { frontend: frontendId, persona: personaId, weightsBytes: await resolveWeights(weights) };
}

class LipSync extends EventTarget {
  #context;
  #node;
  #mailbox;
  #staging = new Int32Array(PAIR_WORDS);
  #pair = new Int32Array(PAIR_WORDS);
  #values = new Float32Array(this.#pair.buffer);
  #portOriginLow = 0;
  #portOriginHigh = 0;
  #portStarted = false;
  #resolveDispose = null;
  #disposePromise = null;
  #settleFinish = null;
  #finishPromise = null;
  #finished = false;
  #renderDelay;
  #sources = new Map();
  #sink = null;
  #tuning;

  constructor(context, node, mailbox, tuning, lookaheadTicks) {
    super();
    this.#context = context;
    this.#node = node;
    this.#mailbox = mailbox;
    this.#tuning = tuning;
    this.#renderDelay = (lookaheadTicks + 1) / 100;
    node.port.onmessage = ({ data }) => {
      if (data?.kind === "disposed") {
        this.#resolveDispose?.();
        return;
      }
      if (!data || this.#disposePromise) return;
      if (data.kind === "finished") {
        this.#finished = data.ok;
        this.#settleFinish?.(data.ok ? undefined : new Error("Pyoko worklet finish failed"));
      } else if (data.kind === "controlerror") {
        const { code, message } = controlError(data.status);
        this.dispatchEvent(new CustomEvent("controlerror", {
          detail: { tick: data.tick || undefined, code, message },
        }));
      } else if (data.kind === "frames") {
        this.#pair.set(data.words.subarray(0, PAIR_WORDS));
        this.#portOriginLow = data.words[PAIR_WORDS];
        this.#portOriginHigh = data.words[PAIR_WORDS + 1];
        this.#portStarted = true;
      } else if (data.kind === "state") {
        const { tick, mouth, eyesClosed, dialogue, mouthChanged, eyesChanged, dialogueChanged } =
          data;
        if (mouthChanged) {
          this.dispatchEvent(new CustomEvent("mouthchange", {
            detail: { tick, mouth: MouthNames[mouth] ?? "closed" },
          }));
        }
        if (dialogueChanged) {
          this.dispatchEvent(new CustomEvent("dialoguechange", {
            detail: { tick, dialogue: DialogueNames[dialogue] ?? "listening" },
          }));
        }
        if (eyesChanged) {
          this.dispatchEvent(new CustomEvent("blink", { detail: { tick, eyesClosed } }));
        }
      }
    };
    node.onprocessorerror = () => {
      this.#settleFinish?.(new Error("Pyoko AudioWorklet processor failed"));
      this.dispatchEvent(new Event("processorerror"));
    };
  }

  get disposed() {
    return this.#disposePromise !== null;
  }

  get finished() {
    return this.#finished;
  }

  /** Attach a silent analysis branch and return a function that detaches it. */
  attach(input) {
    this.#ensureOpen();
    if (this.#sources.has(input)) return this.#sources.get(input);
    const source = typeof MediaStream !== "undefined" && input instanceof MediaStream
      ? this.#context.createMediaStreamSource(input)
      : input;
    if (
      !source || typeof source.connect !== "function" || typeof source.disconnect !== "function"
    ) {
      throw new TypeError("Pyoko attach expects an AudioNode or MediaStream");
    }

    source.connect(this.#node);
    const detach = () => {
      if (this.#sources.get(input) !== detach) return;
      try {
        source.disconnect(this.#node);
      } catch (err) {
        if (err?.name !== "InvalidAccessError") throw err;
      }
      this.#sources.delete(input);
    };
    this.#sources.set(input, detach);
    if (!this.#sink) {
      try {
        const sink = this.#context.createGain();
        sink.gain.value = 0;
        this.#node.connect(sink);
        sink.connect(this.#context.destination);
        this.#sink = sink;
      } catch (err) {
        this.#node.disconnect();
        detach();
        throw err;
      }
    }
    return detach;
  }

  setDialogue(mode, tick) {
    this.#sendDialogue(mode, tick);
  }

  setPartnerSpeaking(speaking, tick) {
    this.#sendDialogue(speaking ? "partnerStarted" : "partnerStopped", tick);
  }

  #sendDialogue(event, tick) {
    this.#ensureOpen();
    this.#node.port.postMessage({
      kind: "event",
      event: resolveEnum(event, DialogueEvent, "dialogue"),
      tick: resolveTick(tick),
    });
  }

  setEmotion(emotion, tick) {
    this.#ensureOpen();
    this.#node.port.postMessage({
      kind: "emotion",
      ...encodeEmotion(emotion),
      tick: resolveTick(tick),
    });
  }

  configure(options) {
    this.#ensureOpen();
    const settings = resolveSettings({ ...this.#tuning, ...options });
    this.#node.port.postMessage({ kind: "configure", ...settings });
    this.#tuning = settings;
  }

  /** Read at the audio clock, optionally reusing a caller-owned frame. */
  read(frame = createFrame()) {
    this.#ensureActive();
    return this.#pullFrames(this.#finished ? Infinity : undefined, frame);
  }

  sample(seconds, frame = createFrame()) {
    this.#ensureActive();
    if (!Number.isFinite(seconds)) {
      throw new RangeError("Pyoko frame time must be finite");
    }
    return this.#pullFrames(seconds, frame);
  }

  finish(options) {
    this.#ensureActive();
    if (this.#finishPromise) return this.#finishPromise;
    if (this.#context.state === "closed") {
      return Promise.reject(new Error("Cannot finish Pyoko on a closed AudioContext"));
    }
    const pad = padPartialTick(options);
    this.#finishPromise = new Promise((resolve, reject) => {
      const timer = setTimeout(
        () => this.#settleFinish?.(new Error("Timed out waiting for Pyoko AudioWorklet to finish")),
        2000,
      );
      this.#settleFinish = (error) => {
        clearTimeout(timer);
        this.#settleFinish = null;
        if (error) reject(error);
        else resolve();
      };
      try {
        this.#node.port.postMessage({ kind: "finish", padPartialTick: pad });
      } catch (error) {
        this.#settleFinish(error);
      }
    });
    return this.#finishPromise;
  }

  dispose() {
    if (this.#disposePromise) return this.#disposePromise;
    this.#settleFinish?.(new Error("Pyoko lip sync was disposed before finishing"));
    const acknowledgement = this.#context.state === "closed"
      ? Promise.resolve()
      : new Promise((resolve) => {
        const timer = setTimeout(() => {
          this.#resolveDispose = null;
          resolve();
        }, 250);
        this.#resolveDispose = () => {
          clearTimeout(timer);
          this.#resolveDispose = null;
          resolve();
        };
        this.#node.port.postMessage({ kind: "dispose" });
      });
    this.#disposePromise = acknowledgement.finally(() => {
      for (const detach of this.#sources.values()) detach();
      this.#node.disconnect();
      this.#sink?.disconnect();
      this.#sink = null;
      this.#node.onprocessorerror = null;
      this.#node.port.onmessage = null;
      this.#node.port.close();
    });
    return this.#disposePromise;
  }

  [Symbol.asyncDispose]() {
    return this.dispose();
  }

  #ensureActive() {
    if (this.disposed) throw new Error("Pyoko lip sync has been disposed");
  }

  #ensureOpen() {
    this.#ensureActive();
    if (this.#finished) throw controlError(-4);
    if (this.#finishPromise) throw new Error("Pyoko lip sync stream is finishing");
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
          ? Math.max(
            0,
            this.#context.currentTime - origin / this.#context.sampleRate - this.#renderDelay,
          )
          : 0;
      }
    } else if (audioRelativeSeconds === undefined) {
      const origin = this.#portStarted
        ? (this.#portOriginLow >>> 0) + (this.#portOriginHigh >>> 0) * 0x100000000
        : 0;
      audioRelativeSeconds = this.#portStarted
        ? Math.max(
          0,
          this.#context.currentTime - origin / this.#context.sampleRate - this.#renderDelay,
        )
        : 0;
    }
    return writePairToFrame(this.#pair, this.#values, audioRelativeSeconds, targetFrame);
  }
}

class PcmAnalyzer {
  #api;
  #handle;
  #sampleRate;
  #outPtr;
  #outCapFrames;
  #pcmPtr;
  #finished = false;
  #tuning;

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

  get finished() {
    return this.#finished;
  }

  setDialogue(mode, tick) {
    this.#sendDialogue(mode, tick);
  }

  setPartnerSpeaking(speaking, tick) {
    this.#sendDialogue(speaking ? "partnerStarted" : "partnerStopped", tick);
  }

  #sendDialogue(event, tick) {
    this.#ensureOpen();
    const status = this.#api.engine_event(
      this.#handle,
      resolveEnum(event, DialogueEvent, "dialogue"),
      resolveTick(tick),
    );
    if (status !== 0) throw controlError(status);
  }

  setEmotion(emotion, tick) {
    this.#ensureOpen();
    const { warmth, tension, surprise } = encodeEmotion(emotion);
    const status = this.#api.engine_emotion(
      this.#handle,
      warmth,
      tension,
      surprise,
      resolveTick(tick),
    );
    if (status !== 0) throw controlError(status);
  }

  configure(options) {
    this.#ensureOpen();
    const settings = resolveSettings({ ...this.#tuning, ...options });
    const { inputGain, mouthSmoothing } = settings;
    this.#api.engine_configure(this.#handle, inputGain, mouthSmoothing);
    this.#tuning = settings;
  }

  push(pcm) {
    this.#ensureOpen();
    if (!(pcm instanceof Float32Array)) {
      throw new TypeError("Pyoko push expects mono PCM in a Float32Array");
    }
    const frames = [];
    for (let offset = 0; offset < pcm.length; offset += CAPACITY) {
      const count = Math.min(CAPACITY, pcm.length - offset);
      const pcmView = new Float32Array(this.#api.memory.buffer, this.#pcmPtr, count);
      pcmView.set(pcm.subarray(offset, offset + count));
      const emitted = this.#api.engine_push_batch(
        this.#handle,
        count,
        this.#outPtr,
        this.#outCapFrames,
      );
      if (emitted < 0) throw new Error("Pyoko PCM push failed");
      this.#drain(emitted, frames);
    }
    return frames;
  }

  finish(options) {
    this.#ensureActive();
    if (this.#finished) return [];
    const emitted = this.#api.engine_finish_batch(
      this.#handle,
      padPartialTick(options),
      this.#outPtr,
      this.#outCapFrames,
    );
    if (emitted < 0) throw new Error("Pyoko PCM finish failed");
    this.#finished = true;
    const frames = [];
    this.#drain(emitted, frames);
    return frames;
  }

  dispose() {
    if (this.disposed) return;
    this.#api.wasm_free(
      this.#outPtr,
      this.#outCapFrames * FRAME_WORDS * Int32Array.BYTES_PER_ELEMENT,
    );
    this.#api.engine_destroy(this.#handle);
    this.#handle = 0;
  }

  [Symbol.dispose]() {
    this.dispose();
  }

  #ensureActive() {
    if (this.disposed) throw new Error("Pyoko PCM analyzer has been disposed");
  }

  #ensureOpen() {
    this.#ensureActive();
    if (this.#finished) throw controlError(-4);
  }

  #drain(count, frames) {
    if (count === 0) return;
    const buffer = this.#api.memory.buffer;
    const words = new Int32Array(buffer, this.#outPtr, count * FRAME_WORDS);
    const floats = new Float32Array(buffer, this.#outPtr, count * FRAME_WORDS);
    for (let i = 0; i < count; i++) {
      frames.push(writeFrameWordSlice(words, floats, i * FRAME_WORDS, createFrame()));
    }
  }
}

/** Create a silent real-time lip-sync analyzer for a browser AudioContext. */
export async function createLipSync(context, {
  wasm = DEFAULT_WASM_URL,
  workletUrl = DEFAULT_WORKLET_URL,
  tuning,
  ...engineOptions
} = {}) {
  if (!context?.audioWorklet || context.state === "closed") {
    throw new Error("Pyoko requires an open AudioContext with AudioWorklet support");
  }
  validateSampleRate(context.sampleRate);
  const settings = resolveSettings(tuning);
  const [module, options] = await Promise.all([
    loadWasm(wasm),
    resolveEngineOptions(engineOptions),
    context.audioWorklet.addModule(workletUrl),
  ]);

  const shared = typeof SharedArrayBuffer !== "undefined"
    ? new SharedArrayBuffer((STARTED_WORD + 1) * Int32Array.BYTES_PER_ELEMENT)
    : null;
  const node = new AudioWorkletNode(context, "pyoko", {
    channelCount: 1,
    channelCountMode: "explicit",
    outputChannelCount: [1],
    processorOptions: {
      module,
      mailbox: shared,
      protocolVersion: PROTOCOL_VERSION,
      ...options,
      ...settings,
    },
  });

  try {
    const lookaheadTicks = await awaitWorkletReady(node);
    return new LipSync(
      context,
      node,
      shared ? new Int32Array(shared) : null,
      settings,
      lookaheadTicks,
    );
  } catch (err) {
    node.disconnect();
    node.port.close();
    throw err;
  }
}

/** Create a streaming analyzer for mono PCM with an explicit sample rate. */
export async function createPcmAnalyzer({
  sampleRate,
  wasm = DEFAULT_WASM_URL,
  tuning,
  ...engineOptions
} = {}) {
  validateSampleRate(sampleRate);
  const settings = resolveSettings(tuning);
  const [module, options] = await Promise.all([
    loadWasm(wasm),
    resolveEngineOptions(engineOptions),
  ]);
  const { exports: api } = await WebAssembly.instantiate(module);
  if (api.engine_protocol_version?.() !== PROTOCOL_VERSION) {
    throw new Error("Incompatible Pyoko WASM protocol");
  }
  const handle = createWasmEngineHandle(api, { sampleRate, ...options });
  if (!handle) {
    throw new Error(
      options.weightsBytes
        ? "Invalid PYKO weights payload"
        : "Pyoko engine creation failed (or weights not bundled in WASM)",
    );
  }
  const analyzer = new PcmAnalyzer(api, handle, sampleRate);
  analyzer.configure(settings);
  return analyzer;
}

/** Analyze one AudioBuffer from time zero using the buffer's own sample rate. */
export async function analyzeAudio(audio, options) {
  if (
    !audio || typeof audio.getChannelData !== "function"
    || !Number.isInteger(audio.numberOfChannels)
    || audio.numberOfChannels < 1
  ) {
    throw new TypeError("Pyoko analyzeAudio expects an AudioBuffer");
  }
  const analyzer = await createPcmAnalyzer({ ...options, sampleRate: audio.sampleRate });
  try {
    const channels = Array.from(
      { length: audio.numberOfChannels },
      (_, i) => audio.getChannelData(i),
    );
    const frames = [];
    const mixed = channels.length > 1 ? new Float32Array(CAPACITY) : null;
    for (let offset = 0; offset < audio.length; offset += CAPACITY) {
      const end = Math.min(offset + CAPACITY, audio.length);
      let pcm = channels[0].subarray(offset, end);
      if (mixed) {
        pcm = mixed.subarray(0, end - offset);
        for (let i = 0; i < pcm.length; i++) {
          let sum = 0;
          for (const channel of channels) sum += channel[offset + i];
          pcm[i] = sum / channels.length;
        }
      }
      frames.push(...analyzer.push(pcm));
    }
    frames.push(...analyzer.finish(options));
    return frames;
  } finally {
    analyzer.dispose();
  }
}
