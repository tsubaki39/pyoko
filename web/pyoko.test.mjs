import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { createLipSync, loadModel } from "./pyoko.mjs";

const wasm = await WebAssembly.compile(readFileSync(new URL("./pyoko.wasm", import.meta.url)));
const weights = readFileSync(new URL("../assets/toneprism.gguf", import.meta.url));

test("the model handle can be released while several independent streams run", async () => {
  const model = await loadModel({ wasm, weights: new Response(weights) });
  const a = model.stream(22050);
  const pcm = Float32Array.from({ length: 9013 }, (_, i) => Math.sin(i * 0.13) * 0.4);
  const first = a.push(pcm.subarray(0, 1024));
  const b = model.stream(22050);
  model.dispose();
  const frames = [...first, ...a.push(pcm.subarray(1024)), ...a.flush()];
  assert.deepEqual(frames, [...b.push(pcm), ...b.flush()]);
  assert.equal(frames.length, 41);
  assert.equal(a.latest, frames.at(-1));
  assert.deepEqual(a.flush(), []);
  frames.forEach((frame, i) => {
    assert.equal(frame.tick, i + 1);
    for (const f of [...frame.vowels, frame.speech, frame.closure, frame.open]) {
      assert.ok(f >= 0 && f <= 1);
    }
    assert.ok(Math.abs(frame.form) <= 1);
  });
  a.reset();
  assert.equal(a.latest.tick, 0);
  a.dispose();
  b.dispose();
  assert.throws(() => a.push(pcm));
  assert.throws(() => model.stream(16000));
});

test("invalid inputs and subarray weights", async () => {
  const buffer = Buffer.concat([Buffer.alloc(7), weights, Buffer.alloc(8)]);
  const model = await loadModel({ wasm, weights: buffer.subarray(7, 7 + weights.length) });
  assert.throws(() => model.stream(16000.5), RangeError);
  assert.throws(() => model.stream(0), RangeError);
  model.dispose();
  await assert.rejects(loadModel({ wasm, weights: weights.subarray(0, 12) }), /GGUF/);
  await assert.rejects(createLipSync({ state: "closed" }), /closed/);
  await assert.rejects(createLipSync({ state: "running" }), /AudioWorklet/);
});

test("the WebAssembly module includes a ready-to-use model", async () => {
  const model = await loadModel({ wasm });
  const stream = model.stream(48000);
  const frames = stream.push(new Float32Array(4800));
  assert.equal(frames.length, 10 - model.lookahead);
  assert.equal(stream.flush().length, model.lookahead);
  assert.equal(stream.latest.open, 0);
  stream.dispose();
  model.dispose();
});

test("reset waits for the worklet, settles on disposal and reports processor failures", async (t) => {
  globalThis.AudioWorkletNode = class extends EventTarget {
    constructor() {
      super();
      const { port1, port2 } = new MessageChannel();
      this.port = port1;
      this.processor = port2;
      port2.postMessage({ lookahead: 1 });
    }
    disconnect() {
      this.processor.close();
    }
  };
  t.after(() => delete globalThis.AudioWorkletNode);
  const context = { state: "running", audioWorklet: { addModule() {} } };
  const sync = await createLipSync(context, { wasm });
  const first = sync.reset();
  const second = sync.reset();
  sync.node.processor.postMessage("reset");
  await first;
  sync.dispose();
  await second;
  await sync.reset();

  for (const type of ["processorerror", "error"]) {
    const broken = await createLipSync(context, { wasm });
    const pending = broken.reset();
    broken.node.dispatchEvent(new Event(type));
    await assert.rejects(pending, /AudioWorklet failed/);
  }
});

test("a worklet preserves timing across TTS gaps and drains before returning to rest", async () => {
  const received = [];
  let Processor;
  globalThis.AudioWorkletProcessor = class {
    port = {
      postMessage(frame) {
        if (frame.tick !== undefined) received.push(frame);
      },
      close() {},
    };
  };
  globalThis.registerProcessor = (_, processor) => {
    Processor = processor;
  };
  globalThis.sampleRate = 48000;
  // Bundlers can inline the worklet without a base URL for relative imports.
  const source = readFileSync(new URL("./pyoko-worklet.mjs", import.meta.url));
  await import(`data:text/javascript;base64,${source.toString("base64")}`);
  const worklet = new Processor({ processorOptions: { module: wasm } });
  const model = await loadModel({ wasm, weights });
  const direct = model.stream(sampleRate);
  const expected = [];
  const silence = new Float32Array(128);
  function render(...input) {
    const output = Array.from({ length: input.length || 1 }, () => new Float32Array(128));
    worklet.process([input], [output]);
    return output;
  }
  // Cut a voiced /a/ off near its peak.
  const audio = Float32Array.from({ length: 72 * 128 }, (_, i) => {
    const t = i / sampleRate;
    const hz = 110 + 80 * t;
    const age = (t * hz % 1) / hz;
    const wave = (f) => Math.sin(2 * Math.PI * f * age);
    return (0.19 * wave(730) + 0.11 * wave(1090) + 0.05 * wave(2440)) * Math.exp(-300 * age);
  });
  for (let i = 0; i < audio.length / 128; i++) {
    const gap = i === 25 || i === 26;
    const block = audio.subarray(i * 128, (i + 1) * 128);
    if (gap) {
      assert.deepEqual(render(), [silence]);
    } else {
      // The stereo mix equals the reference mono signal. Playback stays stereo.
      const left = block.map((v) => v * 2);
      assert.deepEqual(render(left, silence), [left, silence]);
    }
    expected.push(...direct.push(gap ? silence : block));
    assert.equal(received.length, expected.length);
  }
  for (let i = 0; i < 96; i++) {
    const before = received.length;
    render();
    expected.push(...direct.push(silence));
    assert.ok(received.length <= before + 1);
  }
  const count = received.length - 1;
  assert.ok(count > Math.ceil(audio.length * 100 / sampleRate));
  assert.deepEqual(received.slice(0, count), expected.slice(0, count));
  assert.equal(received.at(-1).tick, 0);
  render(silence);
  for (let i = 0; i < 96; i++) render();
  assert.deepEqual(received.slice(-2).map((f) => f.tick), [1, 0]);

  // An explicit interruption must discard the partial tick and release.
  render(audio.subarray(0, 128));
  worklet.port.onmessage({ data: "reset" });
  const before = received.length;
  for (let i = 0; i < 96; i++) render();
  assert.equal(received.length, before);
  for (let i = 0; i < 8; i++) render(silence);
  assert.deepEqual(received.slice(before).map((f) => f.tick), [1]);
  direct.dispose();
  model.dispose();
  worklet.port.onmessage({ data: "dispose" });
  assert.equal(worklet.process([[]]), false);
});
