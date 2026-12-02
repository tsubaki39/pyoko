// @ts-self-types="./pyoko.d.ts"
import {
  createAnimator as createAnimatorCore,
  createLipSync as createLipSyncCore,
} from "./core.mjs";
import {
  createFrame,
  PROTOCOL_VERSION,
  resolveFlushMode,
  resolveInputGain,
  validateSampleRate,
  WORKLET_LAYOUT,
  writeFramePair,
  writeFrameWordSlice,
} from "./protocol.mjs";

export {
  createAnimatorFrame,
  createFrame,
  LIVE2D_PROFILE,
  Parameters,
  Profile,
  VRM0_PROFILE,
  VRM1_PROFILE,
} from "./core.mjs";

const { CAPACITY, FRAME_WORDS, PAIR_START } = WORKLET_LAYOUT;
const DEFAULT_WASM_URL = new URL("./pyoko.wasm", import.meta.url);
const DEFAULT_WORKLET_URL = new URL("./pyoko-worklet.mjs", import.meta.url);
const SNAPSHOT_REQUEST = Object.freeze({ kind: "snapshot" });
const moduleCache = new Map();

/** Fetch and compile a WASM module, deduplicating URL loads. */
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

async function loadWeights(weights) {
  if (typeof weights !== "string" && !(weights instanceof URL)) return weights;
  const response = await fetch(weights);
  if (!response.ok) throw new Error(`Could not fetch Pyoko weights (${response.status})`);
  return response.arrayBuffer();
}

async function loadAssets(wasm, weights) {
  return await Promise.all([loadWasm(wasm), loadWeights(weights)]);
}

function awaitWorkletReady(node) {
  return new Promise((resolve, reject) => {
    const finish = (fn, value) => {
      clearTimeout(timer);
      node.onprocessorerror = null;
      node.port.onmessage = null;
      fn(value);
    };
    const timer = setTimeout(
      () => finish(reject, new Error("Timed out waiting for Pyoko AudioWorklet initialization")),
      2000,
    );
    node.onprocessorerror = (event) =>
      finish(reject, new Error(event?.message ?? "Pyoko AudioWorklet initialization failed"));
    node.port.onmessage = ({ data }) => {
      if (data?.kind === "ready") {
        if (data.protocolVersion === PROTOCOL_VERSION) finish(resolve, data.lookaheadTicks);
        else finish(reject, new Error("Incompatible Pyoko AudioWorklet protocol"));
      } else if (data?.kind === "error") {
        finish(reject, new Error(data.message));
      }
    };
  });
}

class LipSyncWorklet extends EventTarget {
  #context;
  #node;
  #mailbox;
  #pair;
  #staging;
  #values;
  #lookaheadTicks;
  #pendingSnapshot = false;
  #disposePromise = null;
  #failure = null;
  #nextId = 0;
  #pending = new Map();
  #sources = new Map();

  constructor(context, node, mailbox, lookaheadTicks) {
    super();
    this.#context = context;
    this.#node = node;
    this.#mailbox = mailbox;
    this.#pair = new Int32Array(2 * FRAME_WORDS);
    this.#staging = new Int32Array(2 * FRAME_WORDS);
    this.#values = new Float32Array(this.#pair.buffer);
    this.#lookaheadTicks = lookaheadTicks;

    node.port.onmessage = ({ data }) => {
      if (!data) return;
      if (data.kind === "ack") {
        this.#pending.get(data.id)?.(data.error ? new Error(data.error) : undefined);
      } else if (!this.disposed && data.kind === "frames") {
        this.#pair.set(data.words);
        this.#pendingSnapshot = false;
      }
    };
    node.onprocessorerror = () => {
      this.#failure = new Error("Pyoko AudioWorklet processor failed");
      for (const settle of this.#pending.values()) settle(this.#failure);
      this.dispatchEvent(new Event("processorerror"));
    };
  }

  get node() {
    return this.#node;
  }

  get sampleRate() {
    return this.#context.sampleRate;
  }

  get lookaheadTicks() {
    return this.#lookaheadTicks;
  }

  get disposed() {
    return this.#disposePromise !== null;
  }

  /** Add an input edge and return a function that detaches that edge. */
  attach(input) {
    this.#check();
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
      } catch (error) {
        if (error?.name !== "InvalidAccessError") throw error;
      } finally {
        this.#sources.delete(input);
      }
    };
    this.#sources.set(input, detach);
    return detach;
  }

  #check() {
    if (this.disposed) throw new Error("Pyoko AudioWorklet has been disposed");
    if (this.#failure) throw this.#failure;
  }

  async configure({ inputGain } = {}) {
    this.#check();
    if (this.#context.state === "closed") throw new Error("The AudioContext is closed");
    if (inputGain === undefined) return;
    await this.#operation("configure", { inputGain: resolveInputGain(inputGain) });
  }

  #operation(kind, fields, timeout = 2000) {
    const id = ++this.#nextId;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(
        () => settle(new Error(`Timed out waiting for Pyoko ${kind}`)),
        timeout,
      );
      const settle = (error) => {
        clearTimeout(timer);
        this.#pending.delete(id);
        if (error) reject(error);
        else resolve();
      };
      this.#pending.set(id, settle);
      try {
        this.#node.port.postMessage({ kind, id, ...fields });
      } catch (error) {
        settle(error);
      }
    });
  }

  async flush({ flushMode = "pad" } = {}) {
    this.#check();
    resolveFlushMode(flushMode);
    if (this.#context.state === "closed") throw new Error("The AudioContext is closed");
    await this.#operation("flush", { flushMode });
  }

  async reset({ preserveCmvn = false } = {}) {
    this.#check();
    if (this.#context.state === "closed") throw new Error("The AudioContext is closed");
    await this.#operation("reset", { preserveCmvn });
  }

  dispose() {
    if (this.#disposePromise) return this.#disposePromise;
    for (const settle of this.#pending.values()) {
      settle(new Error("Pyoko AudioWorklet was disposed"));
    }
    const acknowledgement = this.#context.state === "closed" || this.#failure
      ? Promise.resolve()
      : this.#operation("dispose", undefined, 250).catch(() => {});
    this.#disposePromise = acknowledgement.finally(() => {
      try {
        for (const detach of this.#sources.values()) detach();
      } finally {
        this.#node.onprocessorerror = null;
        this.#node.port.onmessage = null;
        this.#node.port.close();
      }
    });
    return this.#disposePromise;
  }

  [Symbol.asyncDispose]() {
    return this.dispose();
  }

  #pull() {
    this.#check();
    const mailbox = this.#mailbox;
    if (!mailbox) {
      if (!this.#pendingSnapshot && this.#context.state !== "closed") {
        this.#node.port.postMessage(SNAPSHOT_REQUEST);
        this.#pendingSnapshot = true;
      }
      return;
    }
    for (let attempt = 0; attempt < 3; attempt++) {
      const sequence = Atomics.load(mailbox, 0);
      if (sequence & 1) continue;
      for (let i = 0; i < this.#staging.length; i++) {
        this.#staging[i] = Atomics.load(mailbox, PAIR_START + i);
      }
      if (Atomics.load(mailbox, 0) === sequence) {
        this.#pair.set(this.#staging);
        return;
      }
    }
  }

  /** Read the latest available frame. A port-only node refreshes it asynchronously. */
  read(frame = createFrame()) {
    this.#pull();
    return writeFrameWordSlice(this.#pair, this.#values, FRAME_WORDS, frame);
  }

  /** Sample the latest pair on the caller's stream-relative clock. */
  sample(seconds, frame = createFrame()) {
    this.#pull();
    if (!Number.isFinite(seconds)) throw new RangeError("Pyoko frame time must be finite");
    return writeFramePair(this.#pair, this.#values, seconds, frame);
  }
}

export async function createLipSync(context, {
  wasm,
  workletUrl = DEFAULT_WORKLET_URL,
  weights,
  inputGain,
  frontend = "micro",
} = {}) {
  if (!context?.audioWorklet || context.state === "closed") {
    throw new Error("Pyoko requires an open AudioContext with AudioWorklet support");
  }
  validateSampleRate(context.sampleRate);
  const gain = resolveInputGain(inputGain);
  const [[module, model]] = await Promise.all([
    loadAssets(wasm, weights),
    context.audioWorklet.addModule(workletUrl),
  ]);

  const words = PAIR_START + 2 * FRAME_WORDS;
  const shared = typeof SharedArrayBuffer === "function"
      && globalThis.crossOriginIsolated !== false
    ? new SharedArrayBuffer(words * Int32Array.BYTES_PER_ELEMENT)
    : null;
  const node = new AudioWorkletNode(context, "pyoko", {
    numberOfInputs: 1,
    numberOfOutputs: 1,
    outputChannelCount: [1],
    channelCount: 1,
    channelCountMode: "explicit",
    processorOptions: {
      frontend,
      inputGain: gain,
      protocolVersion: PROTOCOL_VERSION,
      module,
      weights: model,
      mailbox: shared,
    },
  });
  try {
    const lookahead = await awaitWorkletReady(node);
    const mailbox = shared ? new Int32Array(shared) : null;
    return new LipSyncWorklet(context, node, mailbox, lookahead);
  } catch (error) {
    node.port.close();
    throw error;
  }
}

export async function createAnimator({ wasm, ...options } = {}) {
  return createAnimatorCore(await loadWasm(wasm), options);
}

/** Analyze an AudioBuffer from time zero, using the buffer's sample rate. */
export async function analyzeAudio(audio, { wasm, weights, flushMode = "pad", ...options } = {}) {
  if (
    !audio || typeof audio.getChannelData !== "function"
    || !Number.isInteger(audio.numberOfChannels)
    || audio.numberOfChannels < 1
  ) {
    throw new TypeError("Pyoko analysis expects an AudioBuffer");
  }
  const [module, model] = await loadAssets(wasm, weights);
  const analyzer = createLipSyncCore(module, {
    ...options,
    sampleRate: audio.sampleRate,
    weights: model,
  });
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
    frames.push(...analyzer.flush({ flushMode }));
    return frames;
  } finally {
    analyzer.dispose();
  }
}
