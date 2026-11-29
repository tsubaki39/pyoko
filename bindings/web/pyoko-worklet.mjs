const MOUTH_WORD = 17;
const FRAME_WORDS = 21;
const PAIR_WORDS = FRAME_WORDS * 2;
const PAIR_START = 1;
const ORIGIN_WORD = PAIR_START + PAIR_WORDS;
const STARTED_WORD = ORIGIN_WORD + 2;
const CAPACITY = 4096;

function createHandle(api, { frontend, persona, weightsBytes }) {
  if (!weightsBytes) {
    return api.engine_create(sampleRate, frontend, persona);
  }
  const bytes = weightsBytes instanceof Uint8Array ? weightsBytes : new Uint8Array(weightsBytes);
  const staging = api.wasm_alloc(bytes.length);
  if (!staging) {
    throw new Error("Failed to allocate Pyoko WASM staging buffer for model weights");
  }
  try {
    new Uint8Array(api.memory.buffer, staging, bytes.length).set(bytes);
    return api.engine_create_with_weights(sampleRate, staging, bytes.length, persona);
  } finally {
    api.wasm_free(staging, bytes.length);
  }
}

class PyokoProcessor extends AudioWorkletProcessor {
  constructor({ processorOptions: options }) {
    super();
    this.handle = 0;
    try {
      const {
        module,
        weightsBytes,
        mailbox,
        frontend,
        persona,
        inputGain = 1,
        mouthSmoothing = 0,
      } = options;
      this.api = new WebAssembly.Instance(module).exports;
      this.handle = createHandle(this.api, { frontend, persona, weightsBytes });
      if (!this.handle) {
        throw new Error(
          weightsBytes
            ? "Invalid Pyoko sample rate, persona, or PYKO weights payload"
            : "Invalid Pyoko sample rate, frontend, or persona (or weights not bundled in WASM)",
        );
      }
      this.api.engine_configure(this.handle, inputGain, mouthSmoothing);
      this.cachedBuffer = null;
      this.pcm = null;
      this.frames = null;
      this.syncViews();
      this.mailbox = mailbox ? new Int32Array(mailbox) : null;
      this.started = false;
      this.originLow = 0;
      this.originHigh = 0;
      this.lastMouth = -1;
      this.lastEyes = -1;
      this.lastDialogue = -1;

      this.port.onmessage = ({ data }) => {
        if (!this.handle) return;
        if (data.kind === "event") {
          this.api.engine_event(this.handle, data.event);
        } else if (data.kind === "emotion") {
          this.api.engine_emotion(this.handle, data.warmth, data.tension, data.surprise);
        } else if (data.kind === "configure") {
          this.api.engine_configure(this.handle, data.inputGain, data.mouthSmoothing);
        } else if (data.kind === "dispose") {
          this.api.engine_destroy(this.handle);
          this.handle = 0;
          this.port.postMessage({ kind: "disposed" });
        }
      };

      this.port.postMessage({ kind: "ready" });
    } catch (err) {
      this.port.postMessage({
        kind: "error",
        message: err instanceof Error ? err.message : String(err),
      });
      throw err;
    }
  }

  syncViews() {
    const buffer = this.api.memory.buffer;
    if (buffer !== this.cachedBuffer) {
      this.cachedBuffer = buffer;
      this.pcm = new Float32Array(buffer, this.api.engine_pcm_ptr(this.handle), CAPACITY);
      this.frames = new Int32Array(buffer, this.api.engine_out_ptr(this.handle), PAIR_WORDS);
    }
  }

  emitStateTransitions() {
    const mouth = this.frames[FRAME_WORDS + MOUTH_WORD];
    const eyes = this.frames[FRAME_WORDS + MOUTH_WORD + 1];
    const dialogue = this.frames[FRAME_WORDS + MOUTH_WORD + 2];
    if (mouth !== this.lastMouth || eyes !== this.lastEyes || dialogue !== this.lastDialogue) {
      const tickLow = this.frames[FRAME_WORDS] >>> 0;
      const tickHigh = this.frames[FRAME_WORDS + 1] >>> 0;
      this.port.postMessage({
        kind: "state",
        tick: tickLow + tickHigh * 0x100000000,
        mouth,
        eyesClosed: eyes !== 0,
        dialogue,
        mouthChanged: mouth !== this.lastMouth,
        eyesChanged: eyes !== this.lastEyes,
        dialogueChanged: dialogue !== this.lastDialogue,
      });
      this.lastMouth = mouth;
      this.lastEyes = eyes;
      this.lastDialogue = dialogue;
    }
  }

  publishUpdate() {
    if (this.mailbox) {
      Atomics.add(this.mailbox, 0, 1);
      for (let i = 0; i < PAIR_WORDS; i++) {
        Atomics.store(this.mailbox, PAIR_START + i, this.frames[i]);
      }
      Atomics.add(this.mailbox, 0, 1);
    } else {
      const packet = new Int32Array(PAIR_WORDS + 2);
      packet.set(this.frames, 0);
      packet[PAIR_WORDS] = this.originLow;
      packet[PAIR_WORDS + 1] = this.originHigh;
      this.port.postMessage({ kind: "frames", words: packet }, [packet.buffer]);
    }
    this.emitStateTransitions();
  }

  process(inputs, outputs) {
    if (!this.handle) return false;
    const channel = inputs[0]?.[0];
    const output = outputs[0]?.[0];
    const size = channel?.length ?? output?.length ?? 128;

    if (!this.started) {
      this.started = true;
      this.originLow = currentFrame | 0;
      this.originHigh = Math.floor(currentFrame / 0x100000000);
      if (this.mailbox) {
        Atomics.store(this.mailbox, ORIGIN_WORD, this.originLow);
        Atomics.store(this.mailbox, ORIGIN_WORD + 1, this.originHigh);
        Atomics.store(this.mailbox, STARTED_WORD, 1);
      }
    }

    let updated = false;
    for (let offset = 0; offset < size; offset += CAPACITY) {
      this.syncViews();
      const count = Math.min(CAPACITY, size - offset);
      if (!channel) {
        this.pcm.fill(0, 0, count);
      } else if (offset === 0 && size <= CAPACITY) {
        this.pcm.set(channel);
      } else {
        for (let i = 0; i < count; i++) this.pcm[i] = channel[offset + i];
      }
      const status = this.api.engine_push(this.handle, count);
      if (status < 0) return false;
      if (status === 1) updated = true;
    }

    if (updated) {
      this.syncViews();
      this.publishUpdate();
    }
    return true;
  }
}

registerProcessor("pyoko", PyokoProcessor);
