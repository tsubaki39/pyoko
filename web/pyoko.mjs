import { instantiate, neutral } from "./pyoko-worklet.mjs";

async function bytes(source) {
  if (ArrayBuffer.isView(source)) {
    return new Uint8Array(source.buffer, source.byteOffset, source.byteLength);
  }
  if (source instanceof ArrayBuffer) return new Uint8Array(source);
  const response = source instanceof Response ? source : await fetch(source);
  if (!response.ok) throw new Error(`Could not load ${response.url} (HTTP ${response.status})`);
  return new Uint8Array(await response.arrayBuffer());
}

async function prepare({ wasm = new URL("./pyoko.wasm", import.meta.url), weights }) {
  const [module, data] = await Promise.all([
    wasm instanceof WebAssembly.Module ? wasm : bytes(wasm).then((b) => WebAssembly.compile(b)),
    weights === undefined ? undefined : bytes(weights),
  ]);
  return { module, weights: data };
}

export async function loadModel(options = {}) {
  const { module, weights } = await prepare(options);
  return instantiate(module, weights);
}

export async function createLipSync(context, options = {}) {
  if (context.state === "closed") throw new Error("AudioContext is closed");
  if (!context.audioWorklet || typeof AudioWorkletNode === "undefined") {
    throw new Error("AudioWorklet is unavailable here. Use loadModel() for PCM input.");
  }
  const worklet = options.workletUrl ?? new URL("./pyoko-worklet.mjs", import.meta.url);
  const [processorOptions] = await Promise.all([
    prepare(options),
    context.audioWorklet.addModule(worklet),
  ]);
  const node = new AudioWorkletNode(context, "pyoko", {
    numberOfInputs: 1,
    numberOfOutputs: 1,
    processorOptions,
  });
  let latest = neutral();
  const listeners = new AbortController();
  const { signal } = listeners;

  // The port acknowledges startup and resets in order. Drop old audio until then.
  const pending = [];
  function waitForReply() {
    return new Promise((resolve, reject) => pending.push({ resolve, reject }));
  }

  function close(error) {
    if (signal.aborted) return;
    listeners.abort();
    for (const reply of pending) {
      if (error) reply.reject(error);
      else reply.resolve();
    }
    pending.length = 0;
    node.port.postMessage("dispose");
    node.port.close();
    node.disconnect();
    latest = neutral();
  }

  const failed = () => close(new Error("pyoko AudioWorklet failed"));
  node.addEventListener("processorerror", failed, { signal });
  // Electron 43 (Chromium 150) dispatches this event as "error".
  node.addEventListener("error", failed, { signal });
  node.port.addEventListener("message", ({ data }) => {
    if (data.error) return close(new Error(data.error));
    if (data.lookahead !== undefined) return pending.shift().resolve(data.lookahead);
    if (data === "reset") return pending.shift().resolve();
    if (pending.length) return;
    latest = data;
    options.onFrame?.(data);
  }, { signal });
  const ready = waitForReply();
  node.port.start();

  return {
    node,
    lookahead: await ready,
    get latest() {
      return latest;
    },
    reset() {
      if (signal.aborted || context.state === "closed") return Promise.resolve();
      const done = waitForReply();
      node.port.postMessage("reset");
      latest = neutral();
      options.onFrame?.(latest);
      return done;
    },
    dispose: () => close(),
  };
}
