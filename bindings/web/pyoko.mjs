export const Parameters = Object.freeze([
  "jaw_open", "lip_seal", "a", "i", "u", "e", "o", "smile", "brow_raise", "brow_furrow",
  "blink", "breath", "head_pitch", "head_yaw", "eye_wide",
]);

export const DialogueEvent = Object.freeze({
  automatic: 0, listen: 1, think: 2, speak: 3, interrupt: 4, partnerStarted: 5, partnerStopped: 6,
});

export const Tracks = Object.freeze({ mouth: 1, face: 2, body: 4, all: 7 });

const VALUES_WORD = 2;
const MOUTH_WORD = VALUES_WORD + Parameters.length;
const FRAME_WORDS = MOUTH_WORD + 3;
const PAIR_WORDS = FRAME_WORDS * 2;
const PAIR_START = 1;
const ORIGIN_WORD = PAIR_START + PAIR_WORDS;
const STARTED_WORD = ORIGIN_WORD + 2;

// Shared by the worklet and renderer. The Rust WASM build checks the frame layout.
export const workletLayout = Object.freeze({
  FRAME_WORDS, PAIR_WORDS, PAIR_START, ORIGIN_WORD, STARTED_WORD, CAPACITY: 4096,
});

const retargetInstances = new WeakMap();

function retargetApi(module) {
  let api = retargetInstances.get(module);
  if (!api) {
    api = new WebAssembly.Instance(module).exports;
    retargetInstances.set(module, api);
  }
  return api;
}

/** Prepare a built-in profile or a ProfileSpec object on the main thread. */
export function createRetargeter(module, spec = "live2d") {
  const api = retargetApi(module);
  let handle;
  if (typeof spec === "string") {
    handle = api.pyoko_profile_create(spec === "live2d" ? 0 : spec === "vrm" ? 1 : 2);
  } else {
    const json = new TextEncoder().encode(JSON.stringify(spec));
    const staging = api.pyoko_wasm_json_create(json.length);
    try {
      const raw = api.pyoko_wasm_json_buffer(staging);
      new Uint8Array(api.memory.buffer, raw, json.length).set(json);
      handle = api.pyoko_profile_from_wasm_json(staging);
    } finally {
      api.pyoko_wasm_json_destroy(staging);
    }
  }
  if (!handle) throw new Error("Invalid Pyoko profile");
  const input = api.pyoko_profile_wasm_input(handle);
  const output = api.pyoko_profile_wasm_output(handle);
  const count = api.pyoko_profile_count(handle);
  const decoder = new TextDecoder();
  let cachedBuffer = api.memory.buffer;
  const ids = Object.freeze(Array.from({ length: count }, (_, index) => {
    const span = api.pyoko_profile_wasm_id(handle, index);
    return decoder.decode(new Uint8Array(cachedBuffer, Number(span & 0xffffffffn), Number(span >> 32n)));
  }));
  let canonical = new Float32Array(cachedBuffer, input, Parameters.length);
  let result = new Float32Array(cachedBuffer, output, count);
  return {
    ids,
    /** Returns a reused array in ID order. Masked slots retain their previous values. */
    apply(frame, trackMask = Tracks.all) {
      if (!handle || frame.values.length !== Parameters.length) throw new Error("Invalid retargeter or frame");
      if (api.memory.buffer !== cachedBuffer) {
        cachedBuffer = api.memory.buffer;
        canonical = new Float32Array(cachedBuffer, input, Parameters.length);
        result = new Float32Array(cachedBuffer, output, count);
      }
      canonical.set(frame.values);
      api.pyoko_profile_wasm_apply(handle, trackMask);
      return result;
    },
    dispose() {
      if (handle) api.pyoko_profile_destroy(handle);
      handle = 0;
    },
  };
}

/** Build on the main thread. Connect mono input and keep the node in the active graph. */
export async function createPyoko(context, wasmUrl, {
  frontend = 0, persona = 0, passthrough = false,
} = {}) {
  if (typeof SharedArrayBuffer === "undefined") {
    throw new Error("Pyoko AudioWorklet requires a cross-origin isolated page (COOP and COEP headers)");
  }
  const response = await fetch(wasmUrl);
  if (!response.ok) throw new Error(`Could not fetch Pyoko WASM (${response.status})`);
  const [module] = await Promise.all([
    response.arrayBuffer().then((bytes) => WebAssembly.compile(bytes)),
    context.audioWorklet.addModule(new URL("./pyoko-worklet.mjs", import.meta.url)),
  ]);
  const shared = new SharedArrayBuffer((STARTED_WORD + 1) * Int32Array.BYTES_PER_ELEMENT);
  const mailbox = new Int32Array(shared);
  const node = new AudioWorkletNode(context, "pyoko", {
    channelCount: 1, channelCountMode: "explicit", outputChannelCount: [1],
    processorOptions: { module, mailbox: shared, frontend, persona, passthrough },
  });
  const staging = new Int32Array(PAIR_WORDS);
  const pair = new Int32Array(PAIR_WORDS);
  const values = new Float32Array(pair.buffer);
  const tick = (words, offset) => (words[offset] >>> 0) + (words[offset + 1] >>> 0) * 0x100000000;
  const frame = { tick: 0, values: new Float32Array(Parameters.length), mouth: 0, eyesClosed: false, dialogue: 0 };
  return {
    node,
    createProfile(spec) { return createRetargeter(module, spec); },
    event(event) { node.port.postMessage({ kind: "event", event }); },
    setEmotion(warmth, tension, surprise) {
      node.port.postMessage({ kind: "emotion", warmth, tension, surprise });
    },
    dispose() {
      node.port.postMessage({ kind: "dispose" });
      node.disconnect();
    },
    /** Returns a reused frame object. Copy it if retaining it across calls. */
    sample(audioRelativeSeconds) {
      for (let attempt = 0; attempt < 3; attempt++) {
        const sequence = Atomics.load(mailbox, 0);
        if (sequence & 1) continue;
        for (let i = 0; i < PAIR_WORDS; i++) staging[i] = Atomics.load(mailbox, PAIR_START + i);
        if (Atomics.load(mailbox, 0) === sequence) {
          pair.set(staging);
          break;
        }
      }
      if (audioRelativeSeconds === undefined) {
        const started = Atomics.load(mailbox, STARTED_WORD);
        const origin = started ? (Atomics.load(mailbox, ORIGIN_WORD) >>> 0)
          + (Atomics.load(mailbox, ORIGIN_WORD + 1) >>> 0) * 0x100000000 : 0;
        audioRelativeSeconds = started ? context.currentTime - origin / context.sampleRate - 0.01 : 0;
      }
      const first = tick(pair, 0);
      const last = tick(pair, FRAME_WORDS);
      const time = audioRelativeSeconds * 100;
      const mix = first === last || audioRelativeSeconds >= last * 0.01 ? 1
        : Number.isFinite(time) ? Math.max(0, Math.min(1, (time - first) / (last - first))) : 0;
      for (let i = 0; i < Parameters.length; i++) {
        const index = VALUES_WORD + i;
        frame.values[i] = values[index] + (values[FRAME_WORDS + index] - values[index]) * mix;
      }
      const offset = mix === 1 ? FRAME_WORDS : 0;
      frame.tick = offset ? last : first;
      frame.mouth = pair[offset + MOUTH_WORD];
      frame.eyesClosed = pair[offset + MOUTH_WORD + 1] !== 0;
      frame.dialogue = pair[offset + MOUTH_WORD + 2];
      return frame;
    },
  };
}
