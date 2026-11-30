import {
  assert,
  assertAlmostEquals,
  assertEquals,
  assertNotMatch,
  assertNotStrictEquals,
  assertRejects,
  assertStrictEquals,
  assertThrows,
} from "@std/assert";
import {
  analyzeAudio,
  createFrame,
  createLipSync,
  createPcmAnalyzer,
  loadWasm,
  Profile,
  VRM0_PROFILE,
  VRM1_PROFILE,
} from "pyoko-web";
import { PROTOCOL_VERSION, WORKLET_LAYOUT } from "./protocol.mjs";

const WEIGHTS_PATH = new URL("../../assets/acoustic.pyk", import.meta.url);

function tone(length, sampleRate, amplitude = 0.2) {
  return Float32Array.from(
    { length },
    (_, i) => amplitude * Math.sin((2 * Math.PI * 200 * i) / sampleRate),
  );
}

Deno.test("profiles write only selected tracks and accept the same named frames as the analyzers", () => {
  assertThrows(() => Profile.prepare({ mappings: null }), Error, "Invalid Pyoko profile");
  assertThrows(
    () => Profile.prepare({ mappings: [], extra: true }),
    Error,
    "unknown profile field",
  );

  const frame = createFrame();
  Object.assign(frame.weights, { a: 1, i: 1, u: 1, e: 1, o: 1, blink: 0.625, head_yaw: -0.25 });
  const mouth = Profile.vrm1({ tracks: "mouth" });
  assertEquals(mouth.ids, ["aa", "ih", "ou", "ee", "oh"]);
  const written = [];
  mouth.apply(frame, (id, value) => written.push([id, value]));
  assertEquals(written.map(([id]) => id), mouth.ids);
  assertAlmostEquals(written.reduce((sum, [_, value]) => sum + value, 0), 1, 1e-6);

  const target = { untouched: 0.25 };
  frame.weights.lip_seal = 1;
  assertStrictEquals(mouth.map(frame, target), target);
  assertEquals(target, { untouched: 0.25, aa: 0, ih: 0, ou: 0, ee: 0, oh: 0 });

  const vrm0 = Profile.vrm0();
  const values = vrm0.map(frame);
  assertStrictEquals(values.blink, 0.625);
  assertStrictEquals(values["head.yaw"], -5.625);
  assertEquals(Profile.prepare(VRM1_PROFILE, { tracks: "mouth" }).map(frame), mouth.map(frame));
  assertEquals(Profile.fromJson(JSON.stringify(VRM0_PROFILE)).map(frame), values);
  assertStrictEquals(Profile.vrm, undefined);
  assertStrictEquals(Profile.live2d().map(createFrame()).ParamEyeLOpen, 1);
});

Deno.test("a nested profile mapping leaves the outer result intact", () => {
  const profile = Profile.live2d({ tracks: "mouth" });
  const frame = createFrame();
  Object.assign(frame.weights, { jaw_open: 1, i: 1 });
  const rest = createFrame();
  const result = {};
  profile.apply(frame, (id, value) => {
    result[id] = value;
    if (id === "ParamMouthOpenY") {
      assertEquals(profile.map(rest), { ParamMouthOpenY: 0, ParamMouthForm: 0 });
    }
  });
  assertEquals(result, { ParamMouthOpenY: 1, ParamMouthForm: 1 });
  assert(Object.isFrozen(VRM1_PROFILE.mappings[0].terms[0]));
  assert(Object.isFrozen(VRM1_PROFILE.sum_limits[0].targets));
});

Deno.test("bundled WASM resolves and the standalone worklet has no imports", async () => {
  assertStrictEquals(
    import.meta.resolve("pyoko-web/pyoko.wasm"),
    new URL("./pyoko.wasm", import.meta.url).href,
  );
  assert(await loadWasm() instanceof WebAssembly.Module);
  const worklet = await Deno.readTextFile(new URL("./pyoko-worklet.mjs", import.meta.url));
  assertNotMatch(worklet, /^\s*import\b/m);
  const unrelated = await WebAssembly.compile(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0]));
  await assertRejects(
    () => createPcmAnalyzer({ sampleRate: 16_000, wasm: unrelated }),
    Error,
    "Incompatible Pyoko WASM protocol",
  );
});

Deno.test("profile JSON uses the shared validation contract", async () => {
  const cases = JSON.parse(
    await Deno.readTextFile(new URL("../../tests/fixtures/profile-contract.json", import.meta.url)),
  );
  const frame = createFrame();
  Object.assign(frame.weights, { a: 1, lip_seal: 0.5 });
  for (const { name, profile, expected } of cases) {
    const json = JSON.stringify(profile);
    if (expected) {
      assertEquals(Object.values(Profile.fromJson(json).map(frame)), expected, name);
    } else {
      assertThrows(() => Profile.fromJson(json), Error, "Invalid Pyoko profile");
    }
  }
});

Deno.test("analyzeAudio uses a 48 kHz buffer's rate on every call and downmixes channels", async () => {
  const pcm = tone(48_000, 48_000);
  const opposite = pcm.map((sample) => -sample);
  const audio = {
    sampleRate: 48_000,
    length: pcm.length,
    numberOfChannels: 2,
    getChannelData: (channel) => channel === 0 ? pcm : opposite,
  };
  const options = { frontend: "dsp" };
  const silent = await analyzeAudio(audio, options);
  assertEquals(silent.length, 100);
  assertEquals(silent.at(-1).seconds, 1);
  assert(silent.every((frame) => frame.volume === 0));

  const loud = await analyzeAudio({ ...audio, getChannelData: () => pcm }, options);
  assertEquals(loud[0].tick, 1);
  assertEquals(loud.at(-1).seconds, 1);
  assert(loud.some((frame) => frame.volume > 0.6));
  assertNotStrictEquals(loud[0].weights, loud[1].weights);
});

Deno.test("PCM streaming preserves ticks, level lookahead and custom weights across finish", async () => {
  await assertRejects(() => createPcmAnalyzer(), RangeError, "Hz");
  await assertRejects(() => createPcmAnalyzer({ sampleRate: 16_000.5 }), RangeError, "Hz");
  await assertRejects(
    () => createPcmAnalyzer({ sampleRate: 16_000, frontend: "dsp", weights: new Uint8Array() }),
    RangeError,
    "micro frontend",
  );
  const weights = await Deno.readFile(WEIGHTS_PATH);
  using analyzer = await createPcmAnalyzer({ sampleRate: 16_000, weights, persona: "lively" });
  analyzer.setDialogue("speak");
  analyzer.setEmotion({ warmth: 0.6 });
  const pcm = tone(1_600, 16_000);
  pcm.fill(0, 0, 160);
  const streamed = analyzer.push(pcm);
  const tail = analyzer.finish();
  const frames = [...streamed, ...tail];
  assertEquals(frames.map(({ tick }) => tick), Array.from({ length: 10 }, (_, i) => i + 1));
  assertEquals(tail.length, 3);
  assertEquals(frames[0].volume, 0);
  assert(frames[1].volume > 0.6);
  assert(frames[9].volume > 0.6);
  assert(frames.some((frame) => frame.dialogue === "speaking"));
  assertEquals(analyzer.finish(), []);
  assertThrows(() => analyzer.push(pcm), Error, "finished");
  analyzer.dispose();
  assertThrows(() => analyzer.finish(), Error, "disposed");
});

Deno.test("gain and smoothing updates operate independently on analysis", async () => {
  const pcm = tone(1_600, 16_000, 0.05);
  using normal = await createPcmAnalyzer({ sampleRate: 16_000, frontend: "dsp" });
  using tuned = await createPcmAnalyzer({ sampleRate: 16_000, frontend: "dsp" });
  normal.setDialogue("speak");
  tuned.setDialogue("speak");
  tuned.configure({ inputGain: 2 });
  tuned.configure({ mouthSmoothing: 0.5 });
  const a = normal.push(pcm).at(-1);
  const b = tuned.push(pcm).at(-1);
  assert(b.volume > a.volume);
  assert(b.weights.jaw_open < a.weights.jaw_open);
  assertThrows(() => tuned.configure({ inputGain: -1 }), RangeError);
});

Deno.test("control timing and partial tick policy agree across PCM frontends", async () => {
  for (const frontend of ["micro", "dsp"]) {
    using analyzer = await createPcmAnalyzer({ sampleRate: 16_000, frontend });
    const frames = analyzer.push(new Float32Array(1_600));
    analyzer.setDialogue("listen", 12);
    analyzer.setDialogue("think");
    const late = assertThrows(
      () => analyzer.setDialogue("think", 1),
      RangeError,
      "already been emitted",
    );
    assertEquals(late.code, "late");
    for (let i = 0; i < 62; i++) analyzer.setEmotion({}, 20);
    assertEquals(assertThrows(() => analyzer.setDialogue("speak", 20)).code, "queue-full");
    frames.push(...analyzer.push(new Float32Array(80)), ...analyzer.finish());
    assertEquals(frames.map((f) => f.dialogue), [
      ...Array(10).fill("listening"),
      "thinking",
    ]);
    assert(analyzer.finished);
    assertEquals(assertThrows(() => analyzer.setDialogue("speak")).code, "finished");
  }
  const pcm = new Float32Array(80);
  const audio = {
    sampleRate: 16_000,
    length: pcm.length,
    numberOfChannels: 1,
    getChannelData: () => pcm,
  };
  assertEquals((await analyzeAudio(audio)).map((frame) => frame.tick), [1]);
  assertEquals(await analyzeAudio(audio, { partialTick: "discard" }), []);
});

Deno.test("createLipSync attaches a silent branch, supports sampling and detaches only owned edges", async () => {
  const connections = [];
  const messages = [];
  const edges = (name) => ({
    connect(target) {
      connections.push(["connect", name, target]);
    },
    disconnect(target) {
      connections.push(["disconnect", name, target]);
    },
  });
  const sink = { ...edges("gain"), gain: { value: 1 } };
  const context = {
    destination: {},
    sampleRate: 16_000,
    state: "running",
    currentTime: 0.02,
    createGain: () => sink,
    audioWorklet: { async addModule() {} },
  };
  let node;
  const original = globalThis.AudioWorkletNode;
  const shared = globalThis.SharedArrayBuffer;
  globalThis.SharedArrayBuffer = undefined;
  globalThis.AudioWorkletNode = class {
    constructor() {
      node = this;
      Object.assign(this, edges("node"));
      this.port = {
        onmessage: null,
        close() {},
        postMessage(message) {
          messages.push(message);
          if (message.kind === "dispose") {
            queueMicrotask(() => node.port.onmessage?.({ data: { kind: "disposed" } }));
          } else if (message.kind === "finish") {
            queueMicrotask(() => node.port.onmessage?.({ data: { kind: "finished", ok: true } }));
          }
        },
      };
      queueMicrotask(() =>
        this.port.onmessage({
          data: { kind: "ready", protocolVersion: PROTOCOL_VERSION, lookaheadTicks: 0 },
        })
      );
    }
  };
  try {
    await using lipSync = await createLipSync(context, {
      frontend: "dsp",
      tuning: { inputGain: 2 },
    });
    const input = edges("input");
    input.connect(context.destination);
    const detach = lipSync.attach(input);
    assertStrictEquals(lipSync.attach(input), detach);
    assertEquals(sink.gain.value, 0);
    assertEquals(connections, [
      ["connect", "input", context.destination],
      ["connect", "input", node],
      ["connect", "node", sink],
      ["connect", "gain", context.destination],
    ]);
    lipSync.configure({ mouthSmoothing: 0.2 });
    lipSync.setDialogue("speak");
    assertEquals(messages, [
      { kind: "configure", inputGain: 2, mouthSmoothing: 0.2 },
      { kind: "event", event: 3, tick: 0 },
    ]);

    const { FRAME_WORDS, PAIR_WORDS, VALUES_WORD, MOUTH_WORD } = WORKLET_LAYOUT;
    const received = [];
    lipSync.addEventListener("mouthchange", (ev) => received.push(ev.detail));
    node.port.onmessage({ data: { kind: "state", tick: 2, mouth: 2, mouthChanged: true } });
    assertEquals(received, [{ tick: 2, mouth: "a" }]);
    const failures = [];
    lipSync.addEventListener("controlerror", (ev) => failures.push(ev.detail));
    node.port.onmessage({ data: { kind: "controlerror", status: -2, tick: 1 } });
    node.port.onmessage({ data: { kind: "controlerror", status: -3, tick: 0 } });
    assertEquals(failures, [
      { tick: 1, code: "late", message: "The Pyoko control tick has already been emitted" },
      { tick: undefined, code: "queue-full", message: "The Pyoko stream control queue is full" },
    ]);

    const words = new Int32Array(PAIR_WORDS + 2);
    const values = new Float32Array(words.buffer);
    words[0] = 1;
    words[FRAME_WORDS] = 2;
    words[FRAME_WORDS + MOUTH_WORD] = 2;
    values[FRAME_WORDS + VALUES_WORD] = 1;
    values[FRAME_WORDS * 2 - 1] = 0.5;
    node.port.onmessage({ data: { kind: "frames", words } });
    const snapshot = lipSync.sample(0.02);
    const frame = createFrame();
    assertStrictEquals(lipSync.read(frame), frame);
    assertEquals(frame.seconds, 0.01);
    assertStrictEquals(lipSync.sample(0.015, frame), frame);
    assertEquals(frame.seconds, 0.015);
    assertEquals(frame.weights.jaw_open, 0.5);
    assertEquals(frame.volume, 0.25);
    assertEquals(frame.mouth, "closed");
    assertEquals(snapshot.weights.jaw_open, 1);
    assertEquals(snapshot.mouth, "a");
    assertNotStrictEquals(lipSync.read(), frame);
    assertEquals(lipSync.sample(999).seconds, 0.02);
    assertThrows(() => lipSync.sample(NaN), RangeError, "finite");

    detach();
    detach();
    assertEquals(connections.at(-1), ["disconnect", "input", node]);
    lipSync.attach(input);
    await lipSync.finish({ partialTick: "discard" });
    assertEquals(messages.at(-1), { kind: "finish", padPartialTick: false });
    assert(lipSync.finished);
    assertEquals(lipSync.read().tick, 2);
    assertThrows(() => lipSync.attach(input), Error, "finished");
    const disposing = lipSync.dispose();
    assertStrictEquals(lipSync.dispose(), disposing);
    await disposing;
    assertEquals(
      connections.filter(([action, name]) => action === "disconnect" && name === "input"),
      [
        ["disconnect", "input", node],
        ["disconnect", "input", node],
      ],
    );
    assert(lipSync.disposed);
    assertThrows(() => lipSync.read(), Error, "disposed");
  } finally {
    if (original === undefined) delete globalThis.AudioWorkletNode;
    else globalThis.AudioWorkletNode = original;
    globalThis.SharedArrayBuffer = shared;
  }
});

Deno.test("worklet initializes WASM, publishes input level and renders a silent output", async () => {
  const module = await loadWasm();
  const posted = [];
  let Processor;
  const globals = {
    AudioWorkletProcessor: class {
      port = { onmessage: null, postMessage: (message) => posted.push(message) };
    },
    registerProcessor(_name, constructor) {
      Processor = constructor;
    },
    sampleRate: 16_000,
    currentFrame: 100,
  };
  const original = Object.getOwnPropertyDescriptors(globalThis);
  try {
    Object.assign(globalThis, globals);
    await import("pyoko-web/worklet");
    const processorOptions = { module, frontend: 1, persona: 0, protocolVersion: PROTOCOL_VERSION };
    assertThrows(
      () => new Processor({ processorOptions: { ...processorOptions, protocolVersion: 0 } }),
      Error,
      "Incompatible Pyoko AudioWorklet protocol",
    );
    assertThrows(
      () =>
        new Processor({
          processorOptions: { ...processorOptions, weightsBytes: new Uint8Array([1]) },
        }),
      Error,
      "PYKO weights payload",
    );
    const processor = new Processor({ processorOptions });
    assertEquals(posted.at(-1), {
      kind: "ready",
      protocolVersion: PROTOCOL_VERSION,
      lookaheadTicks: 0,
    });
    const input = tone(320, 16_000);
    const output = new Float32Array(input.length);
    assert(processor.process([[input]], [[output]]));
    assertEquals(output, new Float32Array(input.length));
    const update = posted.find(({ kind }) => kind === "frames");
    const { FRAME_WORDS, PAIR_WORDS } = WORKLET_LAYOUT;
    assertEquals(update.words[PAIR_WORDS], 100);
    assert(new Float32Array(update.words.buffer)[PAIR_WORDS - 1] > 0.6);
    processor.port.onmessage({ data: { kind: "dispose" } });
    assertEquals(posted.at(-1), { kind: "disposed" });

    globalThis.sampleRate = 8_000;
    const slow = new Processor({ processorOptions });
    const quantum = new Float32Array(128);
    assert(slow.process([[quantum]], [[quantum]]));
    slow.port.onmessage({ data: { kind: "event", tick: 0, event: 2 } });
    assert(slow.process([[quantum]], [[quantum]]));
    assertEquals(posted.filter(({ kind }) => kind === "state").at(-1).tick, 2);
    slow.port.onmessage({ data: { kind: "finish", padPartialTick: true } });
    assertEquals(posted.at(-1), { kind: "finished", ok: true });
    assertEquals(posted.filter(({ kind }) => kind === "frames").at(-1).words[FRAME_WORDS], 4);
    slow.port.onmessage({ data: { kind: "dispose" } });
  } finally {
    for (const name of Object.keys(globals)) {
      if (original[name]) Object.defineProperty(globalThis, name, original[name]);
      else delete globalThis[name];
    }
  }
});
