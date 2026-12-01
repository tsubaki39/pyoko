import { createLipSync } from "./core.mjs";
import { PROTOCOL_VERSION, WORKLET_LAYOUT } from "./protocol.mjs";

const { CAPACITY, PAIR_START } = WORKLET_LAYOUT;

class PyokoProcessor extends AudioWorkletProcessor {
  constructor({ processorOptions: options = {} }) {
    super();
    try {
      const { module, mailbox, protocolVersion = PROTOCOL_VERSION } = options;
      if (protocolVersion !== PROTOCOL_VERSION) {
        throw new Error("Incompatible Pyoko AudioWorklet protocol");
      }
      this.stream = createLipSync(module, { ...options, sampleRate });
      this.mailbox = mailbox ? new Int32Array(mailbox) : null;
      const words = this.stream.pairWords;
      if (this.mailbox && this.mailbox.length < PAIR_START + words.length) {
        throw new RangeError("Pyoko AudioWorklet mailbox is too small");
      }
      this.snapshot = this.mailbox ? null : { kind: "frames", words: new Int32Array(words.length) };
      this.port.onmessage = ({ data }) => this.receive(data);
      this.port.postMessage({
        kind: "ready",
        protocolVersion: PROTOCOL_VERSION,
        lookaheadTicks: this.stream.lookaheadTicks,
      });
    } catch (error) {
      this.release();
      this.port.postMessage({ kind: "error", message: String(error.message ?? error) });
      throw error;
    }
  }

  release() {
    this.stream?.dispose();
    this.stream = null;
  }

  receive(data) {
    const stream = this.stream;
    if (!stream || !data) return;
    const { kind, id } = data;
    try {
      switch (kind) {
        case "snapshot":
          this.sendSnapshot();
          break;
        case "configure":
          stream.configure(data);
          this.port.postMessage({ kind: "ack", id });
          break;
        case "flush": {
          stream.flushPcm(data.partialTick);
          this.publish();
          this.sendSnapshot();
          this.port.postMessage({ kind: "ack", id });
          break;
        }
        case "reset":
          stream.reset(data);
          this.publish();
          this.sendSnapshot();
          this.port.postMessage({ kind: "ack", id });
          break;
        case "dispose":
          this.release();
          this.port.postMessage({ kind: "ack", id });
          break;
      }
    } catch (error) {
      if (id !== undefined) {
        this.port.postMessage({ kind: "ack", id, error: String(error.message ?? error) });
      }
    }
  }

  sendSnapshot() {
    if (!this.snapshot) return;
    this.snapshot.words.set(this.stream.pairWords);
    this.port.postMessage(this.snapshot);
  }

  publish() {
    const stream = this.stream;
    const mailbox = this.mailbox;
    if (mailbox) {
      const words = stream.pairWords;
      Atomics.add(mailbox, 0, 1);
      for (let i = 0; i < words.length; i++) Atomics.store(mailbox, PAIR_START + i, words[i]);
      Atomics.add(mailbox, 0, 1);
    }
  }

  process(inputs) {
    const stream = this.stream;
    if (!stream) return false;
    const channel = inputs[0]?.[0];
    if (!channel?.length) return true;
    const pcm = stream.pcm;
    for (let offset = 0; offset < channel.length; offset += CAPACITY) {
      const count = Math.min(CAPACITY, channel.length - offset);
      if (offset === 0 && count === channel.length) pcm.set(channel);
      else for (let i = 0; i < count; i++) pcm[i] = channel[offset + i];
      const emitted = stream.pushPcm(count);
      if (emitted > 0) this.publish();
    }
    return true;
  }
}

registerProcessor("pyoko", PyokoProcessor);
