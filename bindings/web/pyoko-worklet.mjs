const MOUTH_WORD = 17;
const FRAME_WORDS = 21;
const PAIR_WORDS = FRAME_WORDS * 2;
const PAIR_START = 1;
const ORIGIN_WORD = PAIR_START + PAIR_WORDS;
const STARTED_WORD = ORIGIN_WORD + 2;
const CAPACITY = 4096;
const PROTOCOL_VERSION = 1;
// At 8 kHz a tick takes 80 samples, which is the largest batch of frames.
const BATCH_FRAMES = Math.ceil(CAPACITY / 80) + 1;
const BATCH_BYTES = BATCH_FRAMES * FRAME_WORDS * Int32Array.BYTES_PER_ELEMENT;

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
    this.batchPtr = 0;
    try {
      const {
        module,
        weightsBytes,
        mailbox,
        frontend,
        persona,
        protocolVersion,
        inputGain = 1,
        mouthSmoothing = 0,
      } = options;
      if (protocolVersion !== PROTOCOL_VERSION) {
        throw new Error("Incompatible Pyoko AudioWorklet protocol");
      }
      this.api = new WebAssembly.Instance(module).exports;
      if (this.api.engine_protocol_version?.() !== PROTOCOL_VERSION) {
        throw new Error("Incompatible Pyoko WASM protocol");
      }
      this.handle = createHandle(this.api, { frontend, persona, weightsBytes });
      if (!this.handle) {
        throw new Error(
          weightsBytes
            ? "Invalid Pyoko sample rate, persona, or PYKO weights payload"
            : "Invalid Pyoko sample rate, frontend, or persona (or weights not bundled in WASM)",
        );
      }
      this.batchPtr = this.api.wasm_alloc(BATCH_BYTES);
      if (!this.batchPtr) throw new Error("Failed to allocate Pyoko worklet frame buffer");
      this.api.engine_configure(this.handle, inputGain, mouthSmoothing);
      this.cachedBuffer = null;
      this.pcm = null;
      this.frames = null;
      this.syncViews();
      this.mailbox = mailbox ? new Int32Array(mailbox) : null;
      this.started = false;
      this.finished = false;
      this.originLow = 0;
      this.originHigh = 0;
      this.lastMouth = -1;
      this.lastEyes = -1;
      this.lastDialogue = -1;

      this.port.onmessage = ({ data }) => {
        if (!this.handle) return;
        if (data.kind === "event" || data.kind === "emotion") {
          const status = data.kind === "event"
            ? this.api.engine_event(this.handle, data.event, data.tick)
            : this.api.engine_emotion(
              this.handle,
              data.warmth,
              data.tension,
              data.surprise,
              data.tick,
            );
          if (status !== 0) {
            this.port.postMessage({ kind: "controlerror", status, tick: data.tick });
          }
        } else if (data.kind === "configure") {
          this.api.engine_configure(this.handle, data.inputGain, data.mouthSmoothing);
        } else if (data.kind === "finish") {
          const emitted = this.api.engine_finish_batch(
            this.handle,
            data.padPartialTick,
            this.batchPtr,
            BATCH_FRAMES,
          );
          this.finished = true;
          if (emitted > 0) this.publishUpdate(emitted);
          this.port.postMessage({ kind: "finished", ok: emitted >= 0 });
        } else if (data.kind === "dispose") {
          this.release();
          this.port.postMessage({ kind: "disposed" });
        }
      };

      this.port.postMessage({
        kind: "ready",
        protocolVersion: PROTOCOL_VERSION,
        lookaheadTicks: this.api.engine_lookahead_ticks(this.handle),
      });
    } catch (err) {
      this.release();
      this.port.postMessage({
        kind: "error",
        message: err instanceof Error ? err.message : String(err),
      });
      throw err;
    }
  }

  release() {
    if (this.batchPtr) this.api.wasm_free(this.batchPtr, BATCH_BYTES);
    if (this.handle) this.api.engine_destroy(this.handle);
    this.handle = 0;
    this.batchPtr = 0;
  }

  syncViews() {
    const buffer = this.api.memory.buffer;
    if (buffer !== this.cachedBuffer) {
      this.cachedBuffer = buffer;
      this.pcm = new Float32Array(buffer, this.api.engine_pcm_ptr(this.handle), CAPACITY);
      this.frames = new Int32Array(buffer, this.api.engine_out_ptr(this.handle), PAIR_WORDS);
      this.batch = new Int32Array(buffer, this.batchPtr, BATCH_FRAMES * FRAME_WORDS);
    }
  }

  emitStateTransitions(offset) {
    const mouth = this.batch[offset + MOUTH_WORD];
    const eyes = this.batch[offset + MOUTH_WORD + 1];
    const dialogue = this.batch[offset + MOUTH_WORD + 2];
    if (mouth !== this.lastMouth || eyes !== this.lastEyes || dialogue !== this.lastDialogue) {
      const tickLow = this.batch[offset] >>> 0;
      const tickHigh = this.batch[offset + 1] >>> 0;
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

  publishUpdate(emitted) {
    this.syncViews();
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
    for (let i = 0; i < emitted; i++) this.emitStateTransitions(i * FRAME_WORDS);
  }

  process(inputs, outputs) {
    if (!this.handle) return false;
    if (this.finished) return true;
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
      const emitted = this.api.engine_push_batch(this.handle, count, this.batchPtr, BATCH_FRAMES);
      if (emitted < 0) throw new Error("Pyoko worklet PCM push failed");
      if (emitted > 0) this.publishUpdate(emitted);
    }
    return true;
  }
}

registerProcessor("pyoko", PyokoProcessor);
