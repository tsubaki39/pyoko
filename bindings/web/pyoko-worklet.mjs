import { workletLayout } from "./pyoko.mjs";

const { FRAME_WORDS, PAIR_WORDS, PAIR_START, ORIGIN_WORD, STARTED_WORD, CAPACITY } = workletLayout;

class PyokoProcessor extends AudioWorkletProcessor {
  constructor({ processorOptions: options }) {
    super();
    const { module, mailbox, frontend, persona, passthrough } = options;
    this.api = new WebAssembly.Instance(module).exports;
    this.handle = this.api.pyoko_create(sampleRate, frontend, persona);
    if (!this.handle) throw new Error("Invalid Pyoko sample rate, frontend or persona");
    this.pcm = new Float32Array(this.api.memory.buffer, this.api.pyoko_worklet_pcm(this.handle), CAPACITY);
    this.frames = new Int32Array(
      this.api.memory.buffer, this.api.pyoko_worklet_frames(this.handle), PAIR_WORDS,
    );
    this.mailbox = new Int32Array(mailbox);
    this.passthrough = passthrough;
    this.lastTickLow = 0;
    this.lastTickHigh = 0;
    this.started = false;
    this.port.onmessage = ({ data }) => {
      if (!this.handle) return;
      if (data.kind === "event") this.api.pyoko_event(this.handle, data.event);
      if (data.kind === "emotion") {
        this.api.pyoko_emotion(this.handle, data.warmth, data.tension, data.surprise);
      }
      if (data.kind === "dispose") {
        this.api.pyoko_worklet_flush(this.handle);
        this.api.pyoko_destroy(this.handle);
        this.handle = 0;
      }
    };
  }

  process(inputs, outputs) {
    if (!this.handle) return false;
    const channel = inputs[0]?.[0];
    const output = outputs[0]?.[0];
    const size = channel?.length ?? output?.length ?? 128;
    if (!this.started) {
      this.started = true;
      Atomics.store(this.mailbox, ORIGIN_WORD, currentFrame | 0);
      Atomics.store(this.mailbox, ORIGIN_WORD + 1, Math.floor(currentFrame / 0x100000000));
      Atomics.store(this.mailbox, STARTED_WORD, 1);
    }
    for (let offset = 0; offset < size; offset += CAPACITY) {
      const count = Math.min(CAPACITY, size - offset);
      if (!channel) {
        this.pcm.fill(0, 0, count);
      } else if (offset === 0 && size <= CAPACITY) {
        this.pcm.set(channel);
      } else {
        for (let i = 0; i < count; i++) this.pcm[i] = channel[offset + i];
      }
      this.api.pyoko_worklet_push(this.handle, count);
    }
    if (this.passthrough && channel && output) output.set(channel);
    const tickLow = this.frames[FRAME_WORDS];
    const tickHigh = this.frames[FRAME_WORDS + 1];
    if (tickLow !== this.lastTickLow || tickHigh !== this.lastTickHigh) {
      Atomics.add(this.mailbox, 0, 1);
      for (let i = 0; i < PAIR_WORDS; i++) Atomics.store(this.mailbox, PAIR_START + i, this.frames[i]);
      Atomics.add(this.mailbox, 0, 1);
      this.lastTickLow = tickLow;
      this.lastTickHigh = tickHigh;
    }
    return true;
  }
}

registerProcessor("pyoko", PyokoProcessor);
