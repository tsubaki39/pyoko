import { createCharacter, createLipSync } from "./core.mjs";
import { decodeTick, DialogueEvent, PROTOCOL_VERSION, WORKLET_LAYOUT } from "./protocol.mjs";

const { CAPACITY, MOUTH_WORD, PAIR_START } = WORKLET_LAYOUT;
const eventNames = Object.keys(DialogueEvent);

class PyokoProcessor extends AudioWorkletProcessor {
  constructor({ processorOptions: options = {} }) {
    super();
    try {
      const { module, mailbox, mode = "lip-sync", protocolVersion = PROTOCOL_VERSION } = options;
      if (protocolVersion !== PROTOCOL_VERSION) {
        throw new Error("Incompatible Pyoko AudioWorklet protocol");
      }
      if (mode !== "lip-sync" && mode !== "character") {
        throw new RangeError("Invalid Pyoko AudioWorklet mode");
      }
      this.lipSync = mode === "lip-sync";
      this.stream = (this.lipSync ? createLipSync : createCharacter)(
        module,
        { ...options, sampleRate },
      );
      this.mailbox = mailbox ? new Int32Array(mailbox) : null;
      const words = this.stream.pairWords;
      if (this.mailbox && this.mailbox.length < PAIR_START + words.length) {
        throw new RangeError("Pyoko AudioWorklet mailbox is too small");
      }
      this.snapshot = this.mailbox ? null : { kind: "frames", words: new Int32Array(words.length) };
      this.state = {
        kind: "state",
        tick: 0,
        mouth: 0,
        eyesClosed: false,
        dialogue: 0,
        mouthChanged: false,
        eyesChanged: false,
        dialogueChanged: false,
      };
      this.lastMouth = 0;
      this.lastEyes = 0;
      this.lastDialogue = 0;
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
    const { kind, id, tick } = data;
    try {
      switch (kind) {
        case "snapshot":
          this.sendSnapshot();
          break;
        case "event":
          if (
            data.event === DialogueEvent.partnerStarted
            || data.event === DialogueEvent.partnerStopped
          ) {
            stream.setPartnerSpeaking(
              data.event === DialogueEvent.partnerStarted,
              tick || undefined,
            );
          } else {
            stream.setDialogue(eventNames[data.event], tick || undefined);
          }
          break;
        case "emotion":
          stream.setEmotion(data, tick || undefined);
          break;
        case "configure":
          stream.configure(data);
          break;
        case "flush": {
          this.publish(stream.flushPcm(data.partialTick));
          this.sendSnapshot();
          this.port.postMessage({ kind: "ack", id });
          break;
        }
        case "reset":
          stream.reset(data);
          this.publish(0);
          this.emitTransitions(stream.pairWords, stream.frameWords);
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
      } else {
        this.port.postMessage({ kind: "controlerror", code: error.code ?? "invalid", tick });
      }
    }
  }

  sendSnapshot() {
    if (!this.snapshot) return;
    this.snapshot.words.set(this.stream.pairWords);
    this.port.postMessage(this.snapshot);
  }

  emitTransitions(words, offset) {
    if (this.lipSync) return;
    const mouth = words[offset + MOUTH_WORD];
    const eyes = words[offset + MOUTH_WORD + 1];
    const dialogue = words[offset + MOUTH_WORD + 2];
    const mouthChanged = mouth !== this.lastMouth;
    const eyesChanged = eyes !== this.lastEyes;
    const dialogueChanged = dialogue !== this.lastDialogue;
    if (!mouthChanged && !eyesChanged && !dialogueChanged) return;
    const state = this.state;
    state.tick = decodeTick(words, offset);
    state.mouth = this.lastMouth = mouth;
    this.lastEyes = eyes;
    state.eyesClosed = eyes !== 0;
    state.dialogue = this.lastDialogue = dialogue;
    state.mouthChanged = mouthChanged;
    state.eyesChanged = eyesChanged;
    state.dialogueChanged = dialogueChanged;
    this.port.postMessage(state);
  }

  publish(emitted) {
    const stream = this.stream;
    const mailbox = this.mailbox;
    if (mailbox) {
      const words = stream.pairWords;
      Atomics.add(mailbox, 0, 1);
      for (let i = 0; i < words.length; i++) Atomics.store(mailbox, PAIR_START + i, words[i]);
      Atomics.add(mailbox, 0, 1);
    }
    if (!this.lipSync && emitted > 0) {
      const batch = stream.batchWords;
      const stride = stream.frameWords;
      for (let i = 0; i < emitted; i++) this.emitTransitions(batch, i * stride);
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
      if (emitted > 0) this.publish(emitted);
    }
    return true;
  }
}

registerProcessor("pyoko", PyokoProcessor);
