import {
  assert,
  assertAlmostEquals,
  assertEquals,
  assertNotMatch,
  assertStrictEquals,
  assertThrows,
} from "jsr:@std/assert@1.0.19";
import {
  createOfflineAnalyzer,
  createRetargeter,
  Dialogue,
  DialogueEvent,
  DialogueNames,
  Frontend,
  loadPyokoWasm,
  Mouth,
  MouthNames,
  Parameters,
  Persona,
  PyokoEngine,
  Tracks,
  VRM0_PROFILE,
  VRM1_PROFILE,
  VRM_PROFILE,
} from "pyoko-web";

const WASM_PATH = new URL(
  "../wasm/target/wasm32-unknown-unknown/release/pyoko.wasm",
  import.meta.url,
);
const PYKO_WEIGHTS_PATH = new URL("../../assets/acoustic.pyk", import.meta.url);

async function withWorkletProcessor(specifier, sampleRate, run) {
  const module = await loadPyokoWasm();
  const posted = [];
  let Processor;
  const globals = {
    AudioWorkletProcessor: class {
      port = {
        onmessage: null,
        postMessage(message) {
          posted.push(message);
        },
      };
    },
    registerProcessor(_name, constructor) {
      Processor = constructor;
    },
    sampleRate,
    currentFrame: 0,
  };
  const original = Object.getOwnPropertyDescriptors(globalThis);
  try {
    Object.assign(globalThis, globals);
    await import(specifier);
    assert(Processor);
    const processorOptions = { module, frontend: Frontend.dsp, persona: Persona.balanced };
    await run({ Processor, posted, processorOptions });
  } finally {
    for (const name of Object.keys(globals)) {
      if (Object.hasOwn(original, name)) {
        Object.defineProperty(globalThis, name, original[name]);
      } else {
        delete globalThis[name];
      }
    }
  }
}

Deno.test("pure-JS ProfileRetargeter needs zero WASM instance and enforces validation & masking", () => {
  assertThrows(() => createRetargeter({ mappings: null }), Error, "Invalid Pyoko profile");
  assertThrows(() => createRetargeter("unknown"), Error, "Unknown built-in profile");
  assertThrows(
    () => createRetargeter({ mappings: [], extra: true }),
    Error,
    "unknown profile field",
  );

  const profile = createRetargeter({
    mappings: [
      {
        id: "閉口",
        track: "mouth",
        terms: [{ source: "lip_seal", scale: 2 }],
        min: 0,
        max: 1,
        offset: 0,
      },
      {
        id: "smile",
        track: "face",
        terms: [{ source: "smile", scale: 1 }],
        min: 0,
        max: 1,
        offset: 0,
      },
    ],
  });
  assertEquals(profile.ids, ["閉口", "smile"]);
  assertStrictEquals(profile.count, 2);
  assertStrictEquals(profile.disposed, false);

  const values = new Float32Array(Parameters.length);
  values[Parameters.indexOf("lip_seal")] = 0.5;
  values[Parameters.indexOf("smile")] = 0.25;

  const result = profile.apply(values);
  assertStrictEquals(result[0], 1);
  assertStrictEquals(result[1], 0.25);

  const visited = [];
  profile.applyEach({ values }, (id, v) => visited.push([id, v]), ["mouth"]);
  assertEquals(visited, [["閉口", 1], ["smile", 0.25]]);

  values.fill(0);
  assertEquals(profile.toObject(values, "mouth"), { "閉口": 0, smile: 0.25 });

  // Built-in VRM vowel sum_limit and lip_seal coupling parity.
  const vrm = createRetargeter("vrm");
  const live2d = createRetargeter("live2d");
  assertStrictEquals(vrm.ids[0], "aa");
  assertStrictEquals(live2d.ids[0], "ParamMouthOpenY");
  const full = new Float32Array(Parameters.length);
  for (const name of ["a", "i", "u", "e", "o"]) full[Parameters.indexOf(name)] = 1;
  const vrmOut = vrm.apply(full);
  const sum = vrmOut.slice(0, 5).reduce((a, b) => a + b, 0);
  assertAlmostEquals(sum, 1, 1e-6);
  full[Parameters.indexOf("lip_seal")] = 1;
  assertEquals([...vrm.apply(full).slice(0, 5)], [0, 0, 0, 0, 0]);

  assertStrictEquals(MouthNames[Mouth.neutralOpen], "neutralOpen");
  assertStrictEquals(DialogueNames[Dialogue.speaking], "speaking");

  profile[Symbol.dispose]();
  assertStrictEquals(profile.disposed, true);
  assertThrows(() => profile.apply({ values }), Error, "disposed");
  vrm.dispose();
  live2d.dispose();
});

Deno.test("VRM 0.x retargets legacy preset names and vrm1 aliases vrm", () => {
  const vrm0 = createRetargeter("vrm0");
  assertEquals(vrm0.ids, ["a", "i", "u", "e", "o", "blink", "joy", "head.pitch", "head.yaw"]);
  assertEquals(VRM0_PROFILE.mappings.map(({ id }) => id), vrm0.ids);
  const vrm = createRetargeter("vrm");
  const vrm1 = createRetargeter("vrm1");
  assertEquals(vrm.ids, [
    "aa",
    "ih",
    "ou",
    "ee",
    "oh",
    "blink",
    "happy",
    "surprised",
    "head.pitch",
    "head.yaw",
  ]);
  assertEquals(vrm1.ids, vrm.ids);
  assertStrictEquals(VRM1_PROFILE, VRM_PROFILE);

  const values = new Float32Array(Parameters.length);
  values.set([0.25, 0.5, 0.75, 1, 0.125], Parameters.indexOf("a"));
  values[Parameters.indexOf("blink")] = 0.625;
  values[Parameters.indexOf("smile")] = 0.375;
  values[Parameters.indexOf("head_pitch")] = 0.5;
  values[Parameters.indexOf("head_yaw")] = -0.25;

  const mouth = vrm0.apply(values, Tracks.mouth);
  for (const [index, numerator] of [10, 20, 30, 32, 5].entries()) {
    assertAlmostEquals(mouth[index], numerator / 97, 1e-6);
  }
  assertEquals([...mouth.slice(5)], [0, 0, 0, 0]);

  values[Parameters.indexOf("lip_seal")] = 1;
  assertEquals([...vrm0.apply(values)], [0, 0, 0, 0, 0, 0.625, 0.375, 11.25, -5.625]);
  vrm0.dispose();
  vrm.dispose();
  vrm1.dispose();
});

Deno.test("worklet and protocol modules isolate zero DOM/window globals", async () => {
  const protocolSrc = await Deno.readTextFile(new URL("./protocol.mjs", import.meta.url));
  const workletSrc = await Deno.readTextFile(new URL("./pyoko-worklet.mjs", import.meta.url));
  assertNotMatch(workletSrc, /^\s*import\b/m);
  assertNotMatch(workletSrc, /pyoko\.mjs/);
  assertNotMatch(protocolSrc, /window|document|AudioWorkletNode|fetch/);
});

Deno.test("package exports resolve pyoko-web/pyoko.wasm and zero-arg loadPyokoWasm compiles it", async () => {
  const expectedHref = new URL("./pyoko.wasm", import.meta.url).href;
  assertStrictEquals(import.meta.resolve("pyoko-web/pyoko.wasm"), expectedHref);

  const module = await loadPyokoWasm();
  assert(module instanceof WebAssembly.Module);
});

Deno.test("PyokoEngine.connect attaches silent sink when destination omitted and dispose handles closed context", async () => {
  const connections = [];
  const disconnections = [];
  const mockSinkGain = {
    gain: { value: 1 },
    connect(target) {
      connections.push(["sink", target]);
      return target;
    },
    disconnect() {
      disconnections.push("sink");
    },
  };
  const mockDest = { id: "destination" };
  const mockContext = {
    sampleRate: 48_000,
    currentTime: 0,
    state: "running",
    destination: mockDest,
    createGain() {
      return mockSinkGain;
    },
  };
  const mockNode = {
    port: { postMessage() {}, onmessage: null },
    parameters: new Map(),
    connect(target) {
      connections.push(["node", target]);
      return target;
    },
    disconnect() {
      disconnections.push("node");
    },
  };
  const mockInput = {
    connect(target) {
      connections.push(["input", target]);
      return target;
    },
    disconnect() {
      disconnections.push("input");
    },
  };

  const engine = new PyokoEngine({
    context: mockContext,
    node: mockNode,
    mailbox: null,
    initialProfile: "live2d",
  });
  engine.connect(mockInput);

  assertStrictEquals(mockSinkGain.gain.value, 0);
  assertEquals(connections, [
    ["input", mockNode],
    ["sink", mockDest],
    ["node", mockSinkGain],
  ]);

  mockContext.state = "closed";
  await engine.dispose();
  assertStrictEquals(engine.disposed, true);
  assert(disconnections.includes("node"));
  assert(disconnections.includes("sink"));
});

Deno.test("PyokoProcessor posts ready on valid options and error on invalid weights", () => {
  return withWorkletProcessor("./pyoko-worklet.mjs?handshake", 48_000, ({
    Processor,
    posted,
    processorOptions,
  }) => {
    const okProc = new Processor({ processorOptions });
    assertEquals(posted.at(-1), { kind: "ready" });
    okProc.port.onmessage({ data: { kind: "dispose" } });

    assertThrows(
      () =>
        new Processor({
          processorOptions: {
            ...processorOptions,
            weightsBytes: new Uint8Array([1, 2, 3]),
          },
        }),
      Error,
      "PYKO weights payload",
    );
    const errMsg = posted.at(-1);
    assertStrictEquals(errMsg.kind, "error");
    assertStrictEquals(typeof errMsg.message, "string");
    assert(errMsg.message.length > 0);
  });
});

Deno.test("standalone pyoko.wasm drives OfflineAnalyzer & dynamic PYKO weights cleanly", async () => {
  const module = await loadPyokoWasm(await Deno.readFile(WASM_PATH));
  const pykBytes = await Deno.readFile(PYKO_WEIGHTS_PATH);

  const analyzer = await createOfflineAnalyzer({
    wasm: module,
    sampleRate: 16_000,
    weights: pykBytes,
    persona: "lively",
  });
  analyzer.speak();
  analyzer.setEmotion({ warmth: 0.6, surprise: 0.2 });

  const pcm = new Float32Array(16_000);
  for (let i = 2_000; i < 12_000; i++) {
    const ph = (i / 16_000) * Math.PI * 2;
    pcm[i] = 0.2 * Math.sin(140 * ph) + 0.2 * Math.sin(740 * ph) + 0.1 * Math.sin(1320 * ph);
  }
  const frames = analyzer.analyze(pcm);
  assertStrictEquals(frames.length, 100);
  assertStrictEquals(frames[0].tick, 1);
  assertStrictEquals(frames[0].seconds, 0.01);
  assertStrictEquals(frames[99].tick, 100);
  assertStrictEquals(frames[99].seconds, 1);
  assert(frames.some((f) => f.dialogueName === "speaking"));
  assert(frames.some((f) => f.values[Parameters.indexOf("jaw_open")] > 0.15));

  analyzer[Symbol.dispose]();
  assertStrictEquals(analyzer.disposed, true);
  assertThrows(() => analyzer.push(pcm), Error, "disposed");

  // Direct standalone WASM ABI error handling without C FFI dependency.
  const api = new WebAssembly.Instance(module).exports;
  assertStrictEquals(api.engine_push(0, 128), -1);
  const badPtr = api.wasm_alloc(4);
  new Uint8Array(api.memory.buffer, badPtr, 4).set(new TextEncoder().encode("PYK6"));
  assertStrictEquals(api.engine_create_with_weights(16_000, badPtr, 4, 0), 0);
  api.wasm_free(badPtr, 4);
});

Deno.test("PyokoEngine EventTarget, applyProfile shortcut, and dispose work cleanly with mock worklet node", async () => {
  const events = [];
  const posted = [];
  let disconnected = false;
  const mockNode = {
    port: {
      onmessage: null,
      postMessage(msg) {
        posted.push(msg);
        if (msg.kind === "dispose") {
          queueMicrotask(() => mockNode.port.onmessage?.({ data: { kind: "disposed" } }));
        }
      },
    },
    connect() {},
    disconnect() {
      disconnected = true;
    },
  };
  const mockContext = { sampleRate: 48_000, currentTime: 0.5 };
  const engine = new PyokoEngine({
    context: mockContext,
    node: mockNode,
    mailbox: null,
    initialProfile: "live2d",
  });
  const unsub = engine.on("mouthchange", (e) => events.push(e.detail));
  mockNode.port.onmessage({
    data: {
      kind: "state",
      tick: 5,
      mouth: Mouth.a,
      eyesClosed: false,
      dialogue: Dialogue.speaking,
      mouthChanged: true,
      eyesChanged: false,
      dialogueChanged: true,
    },
  });
  unsub();
  assertEquals(events, [{ tick: 5, mouth: Mouth.a, mouthName: "a" }]);

  const applied = {};
  engine.applyProfile(
    (id, value) => {
      applied[id] = value;
    },
    Tracks.all,
    0,
  );
  assertStrictEquals(applied.ParamEyeLOpen, 1);

  const vrm0 = engine.useProfile("vrm0");
  assertStrictEquals(engine.profile, vrm0);
  assertStrictEquals(vrm0.ids[6], "joy");

  engine.partner(true);
  assertStrictEquals(posted.at(-1).event, DialogueEvent.partnerStarted);

  await engine[Symbol.asyncDispose]();
  assertStrictEquals(engine.disposed, true);
  assertStrictEquals(disconnected, true);
});

Deno.test("PyokoProcessor defaults passthrough to true and respects explicit false", () => {
  return withWorkletProcessor("pyoko-web/worklet", 16_000, ({ Processor, processorOptions }) => {
    const input = new Float32Array(128).fill(0.25);
    const outDefault = new Float32Array(128);
    const procDefault = new Processor({ processorOptions });
    procDefault.process([[input]], [[outDefault]]);
    assertEquals(outDefault, input);
    procDefault.port.onmessage({ data: { kind: "dispose" } });

    const outMuted = new Float32Array(128);
    const procMuted = new Processor({
      processorOptions: { ...processorOptions, passthrough: false },
    });
    procMuted.process([[input]], [[outMuted]]);
    assertEquals(outMuted, new Float32Array(128));
    procMuted.port.onmessage({ data: { kind: "dispose" } });
  });
});
