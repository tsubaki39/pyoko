// The same ABI is used in the main thread, workers and AudioWorklets.
const CHUNK = 4096;
const FRAME_SIZE = 48;
const CAPACITY = 64; // At 8 kHz, a full input chunk emits at most 52 frames.
const BUFFER_SIZE = CHUNK * 4 + CAPACITY * FRAME_SIZE;

export function neutral() {
  return { tick: 0, vowels: [0, 0, 0, 0, 0], open: 0, form: 0, closure: 0, speech: 0 };
}

function decode(view, i) {
  const base = i * FRAME_SIZE;
  const f = (offset) => view.getFloat32(base + offset, true);
  return {
    tick: Number(view.getBigUint64(base, true)),
    vowels: [f(8), f(12), f(16), f(20), f(24)],
    open: f(28),
    form: f(32),
    closure: f(36),
    speech: f(40),
  };
}

function stream(api, handle, sampleRate) {
  if (!handle) throw new Error("Could not create a pyoko stream");
  const input = api.pyoko_alloc(BUFFER_SIZE);
  const output = input + CHUNK * 4;
  let latest = neutral();
  let pcm, view;

  function check() {
    if (!handle) throw new Error("Stream has been disposed");
    // A second stream can grow the WebAssembly memory and detach existing views.
    if (pcm?.buffer !== api.memory.buffer) {
      pcm = new Float32Array(api.memory.buffer, input, CHUNK);
      view = new DataView(api.memory.buffer, output, CAPACITY * FRAME_SIZE);
    }
  }

  function collect(frames, count) {
    if (count < 0) throw new Error("Failed to process audio");
    for (let i = 0; i < count; i++) {
      latest = decode(view, i);
      frames.push(latest);
    }
  }

  return {
    sampleRate,
    get latest() {
      return latest;
    },
    push(samples) {
      check();
      if (!(samples instanceof Float32Array)) throw new TypeError("Expected mono Float32Array");
      const frames = [];
      for (let i = 0; i < samples.length; i += CHUNK) {
        const chunk = samples.length <= CHUNK ? samples : samples.subarray(i, i + CHUNK);
        pcm.set(chunk);
        collect(frames, api.pyoko_push(handle, input, chunk.length, output, CAPACITY));
      }
      return frames;
    },
    flush() {
      check();
      const frames = [];
      collect(frames, api.pyoko_flush(handle, output, CAPACITY));
      return frames;
    },
    reset() {
      api.pyoko_reset(handle);
      latest = neutral();
    },
    dispose() {
      if (!handle) return;
      api.pyoko_stream_free(handle);
      api.pyoko_dealloc(input, BUFFER_SIZE);
      handle = 0;
    },
  };
}

function loadWeights(api, weights) {
  if (weights === undefined) return api.pyoko_model_bundled();
  const n = weights.byteLength;
  const address = api.pyoko_alloc(n);
  try {
    new Uint8Array(api.memory.buffer, address, n).set(weights);
    return api.pyoko_model_load(address, n);
  } finally {
    api.pyoko_dealloc(address, n);
  }
}

export function instantiate(module, weights) {
  const api = new WebAssembly.Instance(module).exports;
  if (api.pyoko_abi_version?.() !== 8) throw new Error("Expected pyoko ABI 8");
  let model = loadWeights(api, weights);
  if (!model && weights === undefined) {
    throw new Error("This WASM build requires TonePrism weights");
  }
  if (!model) throw new Error("Invalid TonePrism GGUF");
  return {
    lookahead: api.pyoko_model_lookahead(model),
    stream(sampleRate) {
      if (!model) throw new Error("Model has been disposed");
      if (!Number.isInteger(sampleRate) || sampleRate < 8000 || sampleRate > 192000) {
        throw new RangeError("Expected an integer sample rate from 8000 to 192000 Hz");
      }
      return stream(api, api.pyoko_stream_new(model, sampleRate), sampleRate);
    },
    dispose() {
      api.pyoko_model_free(model);
      model = 0;
    },
  };
}

// Also imported by the main thread. The worklet must work as a standalone URL.
if (typeof AudioWorkletProcessor !== "undefined") {
  class PyokoProcessor extends AudioWorkletProcessor {
    constructor({ processorOptions }) {
      super();
      this.samples = 0;
      try {
        const model = instantiate(processorOptions.module, processorOptions.weights);
        this.stream = model.stream(sampleRate);
        this.port.postMessage({ lookahead: model.lookahead });
        model.dispose();
      } catch (error) {
        this.port.postMessage({ error: error.message });
        return;
      }
      this.port.onmessage = ({ data }) => {
        if (data === "reset") {
          this.reset();
          this.port.postMessage("reset");
        } else if (data === "dispose") {
          this.stream.dispose();
          this.stream = null;
          this.port.close();
        }
      };
    }

    reset() {
      this.stream.reset();
      this.samples = 0;
    }

    process(inputs, outputs) {
      if (!this.stream) return false;
      const input = inputs[0];
      const output = outputs[0];
      if (!input.length && !this.samples) return true;

      // Preserve the playback channels. Only the model needs a mono mix.
      for (let c = 0; c < input.length; c++) output[c].set(input[c]);
      let pcm = output[0];
      if (input.length > 1) {
        if (this.mono?.length !== pcm.length) this.mono = new Float32Array(pcm.length);
        for (let i = 0; i < pcm.length; i++) {
          let sum = 0;
          for (let c = 0; c < input.length; c++) sum += input[c][i];
          this.mono[i] = sum / input.length;
        }
        pcm = this.mono;
      }

      // Disconnected inputs leave the output zeroed. Feed those silent quanta
      // at audio speed so short gaps between TTS buffers preserve the lookahead.
      this.samples += pcm.length;
      if (input.length) {
        // The last sample belongs to the tick that contains its start time.
        this.end = Math.floor((this.samples - 1) * 100 / sampleRate) + 1;
      }
      for (const frame of this.stream.push(pcm)) {
        // A TTS source may end mid-vowel. Keep the audio clock running
        // through the release, then stop processing while disconnected.
        if (frame.tick > this.end && frame.open === 0 && frame.form === 0) {
          this.reset();
          this.port.postMessage(this.stream.latest);
          break;
        }
        this.port.postMessage(frame);
      }
      return true;
    }
  }

  registerProcessor("pyoko", PyokoProcessor);
}
