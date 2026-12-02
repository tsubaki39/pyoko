import {
  assert,
  assertAlmostEquals,
  assertEquals,
  assertNotStrictEquals,
  assertRejects,
  assertStrictEquals,
  assertThrows,
} from "@std/assert";
import {
  analyzeAudio,
  createAnimator,
  createAnimatorFrame,
  createFrame,
  createLipSync,
  loadWasm,
  Profile,
  VRM0_PROFILE,
  VRM1_PROFILE,
} from "pyoko-web";
import {
  analyzeAudio as analyzePcm,
  createAnimator as createCoreAnimator,
  createLipSync as createPcmStream,
  Profile as CoreProfile,
} from "pyoko-web/core";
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

  const frame = createAnimatorFrame();
  Object.assign(frame.weights, { a: 1, i: 1, u: 1, e: 1, o: 1, blink: 0.625, head_yaw: -0.25 });
  const mouth = Profile.vrm1({ tracks: "mouth" });
  assertEquals(mouth.ids, ["aa", "ih", "ou", "ee", "oh"]);
  const written = [];
  mouth.applyAnimator(frame, (id, value) => written.push([id, value]));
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
  assertStrictEquals(Profile.live2d().map(createAnimatorFrame()).ParamEyeLOpen, 1);
});

Deno.test("a nested profile mapping leaves the outer result intact", () => {
  const profile = Profile.live2d({ tracks: "mouth" });
  const frame = createAnimatorFrame();
  Object.assign(frame.weights, { jaw_open: 1, i: 1 });
  const rest = createAnimatorFrame();
  const result = {};
  profile.applyAnimator(frame, (id, value) => {
    result[id] = value;
    if (id === "ParamMouthOpenY") {
      assertEquals(profile.map(rest), { ParamMouthOpenY: 0, ParamMouthForm: 0 });
    }
  });
  assertEquals(result, { ParamMouthOpenY: 1, ParamMouthForm: 1 });
  assert(Object.isFrozen(VRM1_PROFILE.mappings[0].terms[0]));
  assert(Object.isFrozen(VRM1_PROFILE.sum_limits[0].targets));
});

Deno.test("both entry points share profiles that write only mouth tracks for lip sync", () => {
  assertStrictEquals(CoreProfile, Profile);
  const lipSync = createFrame();
  lipSync.vowels = [0.5, 0.4, 0.2, 0.3, 0.25];
  lipSync.voice = 0.75;
  lipSync.closure = 0.25;
  lipSync.breath = 0.2;
  const profile = Profile.live2d();
  const values = { ParamEyeLOpen: 0.4 };
  profile.apply(lipSync, (id, value) => values[id] = value);
  assertEquals(values, profile.map(lipSync, { ParamEyeLOpen: 0.4 }));
  assertEquals(Object.keys(values), ["ParamEyeLOpen", "ParamMouthOpenY", "ParamMouthForm"]);
  assertAlmostEquals(values.ParamMouthOpenY, 0.6417, 1e-6);
  assertAlmostEquals(values.ParamMouthForm, 0.1775, 1e-6);
  assertEquals(values.ParamEyeLOpen, 0.4);
  assertEquals(Profile.live2d({ tracks: "face" }).map(lipSync), {});
  assertAlmostEquals(Object.values(Profile.vrm1().map(lipSync)).reduce((a, b) => a + b), 1, 1e-6);
});

Deno.test("bundled WASM resolves and rejects an incompatible module", async () => {
  assertStrictEquals(
    import.meta.resolve("pyoko-web/pyoko.wasm"),
    new URL("./pyoko.wasm", import.meta.url).href,
  );
  assert(await loadWasm() instanceof WebAssembly.Module);
  const unrelated = await WebAssembly.compile(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0]));
  await assertRejects(
    () => createAnimator({ wasm: unrelated }),
    Error,
    "Incompatible Pyoko WASM protocol",
  );
});

Deno.test("profile JSON uses the shared validation contract", async () => {
  const cases = JSON.parse(
    await Deno.readTextFile(new URL("../../tests/fixtures/profile-contract.json", import.meta.url)),
  );
  const frame = createAnimatorFrame();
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
  assert(silent.every((frame) => frame.level === 0));

  const loud = await analyzeAudio({ ...audio, getChannelData: () => pcm }, options);
  assertEquals(loud[0].tick, 1);
  assertEquals(loud.at(-1).seconds, 1);
  assert(loud.some((frame) => frame.level > 0.6));
  assertNotStrictEquals(loud[0].vowels, loud[1].vowels);
  const wasm = await loadWasm();
  assertEquals(analyzePcm(wasm, pcm, { ...options, sampleRate: 48_000 }), loud);
  assertEquals(
    (await analyzeAudio({ ...audio, getChannelData: () => pcm }, { ...options, inputGain: 0 })).map(
      ({ level }) => level,
    ),
    Array(100).fill(0),
  );
});

Deno.test("PCM streaming preserves ticks, level lookahead and custom weights across flush", async () => {
  const wasm = await loadWasm();
  assertThrows(() => createPcmStream(wasm, {}), RangeError, "Hz");
  assertThrows(() => createPcmStream(wasm, { sampleRate: 16_000.5 }), RangeError, "Hz");
  assertThrows(
    () => createPcmStream(wasm, { sampleRate: 16_000, frontend: "dsp", weights: new Uint8Array() }),
    RangeError,
    "micro frontend",
  );
  const weights = await Deno.readFile(WEIGHTS_PATH);
  using analyzer = createPcmStream(wasm, { sampleRate: 16_000, weights });
  const pcm = tone(1_600, 16_000);
  pcm.fill(0, 0, 160);
  const streamed = analyzer.push(pcm);
  const tail = analyzer.flush();
  const frames = [...streamed, ...tail];
  assertEquals(frames.map(({ tick }) => tick), Array.from({ length: 10 }, (_, i) => i + 1));
  assertEquals(tail.length, 3);
  assertEquals(frames[0].level, 0);
  assert(frames[1].level > 0.6);
  assert(frames[9].level > 0.6);

  assertEquals(analyzer.flush(), []);
  assertEquals(analyzer.push(pcm)[0].tick, 11);
  analyzer.reset({ preserveCmvn: true });
  assertEquals(analyzer.read().tick, 0);
  analyzer.dispose();
  assertThrows(() => analyzer.flush(), Error, "disposed");
});

Deno.test("the synchronous core reuses PCM and output views and composes raw frames", async () => {
  const instance = new WebAssembly.Instance(await loadWasm());
  const options = { sampleRate: 16_000, weights: await Deno.readFile(WEIGHTS_PATH) };
  using raw = createPcmStream(instance, options);
  using animator = createCoreAnimator(instance);
  animator.setDialogue("speak");
  const pcm = tone(1_600, 16_000);
  pcm.fill(0, 0, 160);
  assertEquals(raw.sampleRate, 16_000);
  const input = raw.pcm;
  const words = raw.batchWords;
  input.set(pcm);
  assertEquals(raw.pushPcm(pcm.length), 7);
  assertStrictEquals(raw.pcm, input);
  assertStrictEquals(raw.batchWords, words);
  const acoustic = createFrame();
  assertStrictEquals(raw.readFrame(0, acoustic), acoustic);
  assertEquals(acoustic.level, 0);
  const frames = Array.from({ length: 7 }, (_, i) => raw.readFrame(i)).concat(raw.flush());
  assertEquals(analyzePcm(instance, pcm, options), frames);
  const animation = frames.map((frame) => animator.step(frame));
  assertEquals(
    animation.map(({ tick, level }) => [tick, level]),
    frames.map(({ tick, level }) => [tick, level]),
  );
  assert(animation.every(({ dialogue }) => dialogue === "speaking"));
  assertEquals(animator.read(), animation.at(-1));
  assertEquals(frames[1].vowels.length, 5);
  assert(frames[1].level > 0.6);
  const previous = frames.at(-2);
  const current = frames.at(-1);
  assertStrictEquals(raw.sample(0.095, acoustic), acoustic);
  assertEquals(acoustic.tick, previous.tick);
  assertEquals(acoustic.seconds, 0.095);
  for (const key of ["voice", "closure", "accent", "breath", "level"]) {
    assertAlmostEquals(acoustic[key], (previous[key] + current[key]) / 2, 1e-7);
  }
  for (let i = 0; i < 5; i++) {
    assertAlmostEquals(acoustic.vowels[i], (previous.vowels[i] + current.vowels[i]) / 2, 1e-7);
  }
  assertEquals(raw.sample(0.1), current);
  assertEquals(raw.flushPcm(), 0);
  raw.pcm.set(pcm.subarray(0, 80));
  raw.pushPcm(80);
  assertEquals(raw.flush().map((frame) => frame.tick), [11]);
  raw.reset({ preserveCmvn: true });
  animator.reset();
  assertEquals(raw.read().tick, 0);
  assertEquals(animator.step(createFrame()).tick, 0);
  assertEquals(animator.step({ ...createFrame(), tick: undefined }).tick, 1);
  using browserAnimator = await createAnimator();
  const tick = 0x100000000 + 42;
  assertEquals(browserAnimator.step({ ...acoustic, tick }).tick, tick);
  assertEquals(browserAnimator.step({ ...acoustic, tick: undefined }).tick, tick + 1);
  assertEquals(browserAnimator.step({ ...acoustic, tick: 2 }).tick, tick + 1);
  browserAnimator.reset();
  assertEquals(browserAnimator.step({ ...acoustic, tick: 2 }).tick, 2);
});

Deno.test("input gain and animator smoothing tune their respective layers", async () => {
  const wasm = await loadWasm();
  const pcm = tone(1_600, 16_000, 0.05);
  const options = { sampleRate: 16_000, frontend: "dsp" };
  using normal = createPcmStream(wasm, options);
  using boosted = createPcmStream(wasm, options);
  boosted.configure({ inputGain: 2 });
  boosted.configure({});
  boosted.configure({ inputGain: undefined });
  boosted.pcm.set(pcm);
  const count = boosted.pushPcm(pcm.length);
  assertEquals(boosted.pcm.subarray(0, pcm.length), pcm);
  const voice = Array.from({ length: count }, (_, i) => boosted.readFrame(i));
  assert(voice.at(-1).level > normal.push(pcm).at(-1).level);
  assertThrows(() => boosted.configure({ inputGain: -1 }), RangeError);

  using original = createCoreAnimator(wasm);
  using smoothed = createCoreAnimator(wasm);
  smoothed.configure({ mouthSmoothing: 0.5 });
  smoothed.configure({});
  smoothed.configure({ mouthSmoothing: undefined });
  original.setDialogue("speak");
  smoothed.setDialogue("speak");
  const a = voice.map((frame) => original.step(frame)).at(-1);
  const b = voice.map((frame) => smoothed.step(frame)).at(-1);
  assertEquals(a.level, b.level);
  assert(b.weights.jaw_open < a.weights.jaw_open);
});

Deno.test("animation advances by incoming tick delta, including scheduled controls", async () => {
  const wasm = await loadWasm();
  using sequential = createCoreAnimator(wasm);
  using snapshots = createCoreAnimator(wasm);
  const first = { ...createFrame(), tick: 1, voice: 0.8, vowels: [1, 0, 0, 0, 0] };
  const last = { ...first, tick: 6, level: 0.25 };
  for (const animator of [sequential, snapshots]) {
    animator.setDialogue("speak", 2);
    animator.setEmotion({ warmth: 0.8 }, 3);
    animator.setPartnerSpeaking(true, 4);
    assertEquals(animator.step(createFrame()).tick, 0);
    assertEquals(animator.step(first).dialogue, "listening");
  }
  for (let tick = 2; tick < last.tick; tick++) sequential.step({ ...first, tick });
  assertEquals(snapshots.step(last), sequential.step(last));
  assertEquals(snapshots.sample(0.055), sequential.sample(0.055));
  assertEquals(snapshots.step({ ...last, voice: 0 }), sequential.step(last));
  assertEquals(assertThrows(() => snapshots.setDialogue("think", 1)).code, "late");
  for (let i = 0; i < 64; i++) snapshots.setEmotion({}, 20);
  assertEquals(assertThrows(() => snapshots.setDialogue("speak", 20)).code, "queue-full");
});

Deno.test("buffer analysis pads its final tick by default", async () => {
  const pcm = new Float32Array(80);
  const audio = {
    sampleRate: 16_000,
    length: pcm.length,
    numberOfChannels: 1,
    getChannelData: () => pcm,
  };
  assertEquals((await analyzeAudio(audio)).map((frame) => frame.tick), [1]);
  assertEquals(await analyzeAudio(audio, { flushMode: "discard" }), []);
});

Deno.test("worklets accept a caller-owned sink and preserve caller timing and connections", async () => {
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
  const context = {
    destination: {},
    sampleRate: 16_000,
    state: "running",
    currentTime: 0.02,
    audioWorklet: { async addModule() {} },
  };
  let node;
  const original = globalThis.AudioWorkletNode;
  const shared = globalThis.SharedArrayBuffer;
  globalThis.SharedArrayBuffer = undefined;
  globalThis.AudioWorkletNode = class {
    constructor(_context, _name, options) {
      node = this;
      assertEquals(options.numberOfOutputs, 1);
      assertEquals(options.outputChannelCount, [1]);
      assertEquals(options.processorOptions.inputGain, 2);
      Object.assign(this, edges("node"));
      this.port = {
        onmessage: null,
        close() {},
        postMessage(message) {
          messages.push(message);
          if (message.id) {
            queueMicrotask(() => this.onmessage?.({ data: { kind: "ack", id: message.id } }));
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
      inputGain: 2,
    });
    assertEquals(lipSync.sampleRate, context.sampleRate);
    const input = edges("input");
    input.connect(context.destination);
    const detach = lipSync.attach(input);
    assertStrictEquals(lipSync.attach(input), detach);
    assertEquals(connections, [
      ["connect", "input", context.destination],
      ["connect", "input", node],
    ]);
    const sink = { ...edges("sink"), gain: { value: 0 } };
    lipSync.node.connect(sink);
    sink.connect(context.destination);
    assertEquals(connections.slice(-2), [
      ["connect", "node", sink],
      ["connect", "sink", context.destination],
    ]);
    await lipSync.configure({ inputGain: 3 });
    await lipSync.configure({});
    await lipSync.configure({ inputGain: undefined });
    assertEquals(messages, [{ id: 1, kind: "configure", inputGain: 3 }]);
    await assertRejects(() => lipSync.configure({ inputGain: -1 }), RangeError);

    const { FRAME_WORDS } = WORKLET_LAYOUT;
    const words = new Int32Array(2 * FRAME_WORDS);
    const values = new Float32Array(words.buffer);
    words[0] = 1;
    words[FRAME_WORDS] = 2;
    values[FRAME_WORDS + 2] = 1;
    values[FRAME_WORDS * 2 - 1] = 0.5;
    node.port.onmessage({ data: { kind: "frames", words } });
    const snapshot = lipSync.sample(0.02);
    const frame = createFrame();
    assertStrictEquals(lipSync.read(frame), frame);
    assertEquals(frame.seconds, 0.02);
    assertStrictEquals(lipSync.sample(0.015, frame), frame);
    assertEquals(frame.seconds, 0.015);
    assertEquals(frame.vowels[0], 0.5);
    assertEquals(frame.level, 0.25);
    assertEquals(snapshot.vowels[0], 1);
    assertNotStrictEquals(lipSync.read(), frame);
    assertEquals(lipSync.sample(999).seconds, 0.02);
    assertThrows(() => lipSync.sample(NaN), RangeError, "finite");

    detach();
    detach();
    assertEquals(connections.at(-1), ["disconnect", "input", node]);
    lipSync.attach(input);
    await lipSync.flush();
    assertEquals(messages.at(-1), { id: 2, kind: "flush", flushMode: "pad" });
    await lipSync.reset({ preserveCmvn: true });
    assertEquals(messages.at(-1), { id: 3, kind: "reset", preserveCmvn: true });
    assertEquals(lipSync.read().tick, 2);
    assertStrictEquals(lipSync.attach(input), lipSync.attach(input));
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
    assert(!connections.some(([action, name]) => action === "disconnect" && name === "node"));
    assert(lipSync.disposed);
    assertThrows(() => lipSync.read(), Error, "disposed");
  } finally {
    if (original === undefined) delete globalThis.AudioWorkletNode;
    else globalThis.AudioWorkletNode = original;
    globalThis.SharedArrayBuffer = shared;
  }
});

Deno.test("worklet publishes levels through a mailbox or reusable on-demand snapshot", async () => {
  const module = await loadWasm();
  const posted = [];
  const envelopes = [];
  let Processor;
  const globals = {
    AudioWorkletProcessor: class {
      port = {
        onmessage: null,
        postMessage(message) {
          envelopes.push(message);
          posted.push(structuredClone(message));
        },
      };
    },
    registerProcessor(_name, constructor) {
      Processor = constructor;
    },
    sampleRate: 16_000,
  };
  const original = Object.getOwnPropertyDescriptors(globalThis);
  try {
    Object.assign(globalThis, globals);
    await import("pyoko-web/worklet");
    const processorOptions = {
      module,
      frontend: "dsp",
      protocolVersion: PROTOCOL_VERSION,
    };
    assertThrows(
      () => new Processor({ processorOptions: { ...processorOptions, protocolVersion: 0 } }),
      Error,
      "Incompatible Pyoko AudioWorklet protocol",
    );
    assertThrows(
      () =>
        new Processor({
          processorOptions: {
            ...processorOptions,
            frontend: "micro",
            weights: new Uint8Array([1]),
          },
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
    assert(processor.process([[]]));
    assert(processor.process([[input]]));
    assert(!posted.some(({ kind }) => kind === "frames"));
    processor.port.onmessage({ data: { kind: "snapshot" } });
    const update = posted.at(-1);
    const { FRAME_WORDS, PAIR_START } = WORKLET_LAYOUT;
    assertEquals(update.kind, "frames");
    assertEquals(update.words[FRAME_WORDS], 2);
    assert(new Float32Array(update.words.buffer)[2 * FRAME_WORDS - 1] > 0.6);
    const packet = envelopes.at(-1);
    processor.port.onmessage({ data: { kind: "snapshot" } });
    assertStrictEquals(envelopes.at(-1), packet);
    processor.port.onmessage({ data: { kind: "dispose", id: 1 } });
    assertEquals(posted.at(-1), { kind: "ack", id: 1 });

    globalThis.sampleRate = 8_000;
    const slow = new Processor({ processorOptions });
    const quantum = new Float32Array(128);
    assert(slow.process([[quantum]]));
    assert(slow.process([[quantum]]));
    slow.port.onmessage({ data: { kind: "flush", id: 1 } });
    assertEquals(posted.at(-1), { kind: "ack", id: 1 });
    assertEquals(posted.filter(({ kind }) => kind === "frames").at(-1).words[FRAME_WORDS], 4);
    slow.port.onmessage({ data: { kind: "reset", preserveCmvn: true, id: 2 } });
    assertEquals(posted.filter(({ kind }) => kind === "frames").at(-1).words[FRAME_WORDS], 0);
    assert(slow.process([[quantum]]));
    slow.port.onmessage({ data: { kind: "snapshot" } });
    assertEquals(posted.at(-1).words[FRAME_WORDS], 1);
    slow.port.onmessage({ data: { kind: "dispose", id: 3 } });

    globalThis.sampleRate = 16_000;
    const mailbox = new SharedArrayBuffer((PAIR_START + 2 * FRAME_WORDS) * 4);
    const acoustic = new Processor({
      processorOptions: { ...processorOptions, mailbox, inputGain: 0 },
    });
    const words = new Int32Array(mailbox);
    const values = new Float32Array(mailbox);
    acoustic.port.onmessage({ data: { kind: "configure", id: 0 } });
    assertEquals(posted.at(-1), { kind: "ack", id: 0 });
    assert(acoustic.process([[input]]));
    assertEquals(Atomics.load(words, 0) % 2, 0);
    assertEquals(words[PAIR_START + FRAME_WORDS], 2);
    assertEquals(values.at(-1), 0);
    acoustic.port.onmessage({ data: { kind: "configure", inputGain: 2, id: 1 } });
    assertEquals(posted.at(-1), { kind: "ack", id: 1 });
    assert(acoustic.process([[input]]));
    assertEquals(words[PAIR_START + FRAME_WORDS], 4);
    assert(values.at(-1) > 0.6);
    acoustic.port.onmessage({ data: { kind: "reset", id: 2 } });
    assertEquals(words[PAIR_START + FRAME_WORDS], 0);
    acoustic.port.onmessage({ data: { kind: "dispose", id: 3 } });
  } finally {
    for (const name of Object.keys(globals)) {
      if (original[name]) Object.defineProperty(globalThis, name, original[name]);
      else delete globalThis[name];
    }
  }
});
