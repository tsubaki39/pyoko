import {
  createOfflineAnalyzer,
  createRetargeter,
  Dialogue,
  DialogueNames,
  loadPyokoWasm,
  Mouth,
  MouthNames,
  Parameters,
  PyokoEngine,
  Tracks,
} from "pyoko";

function deepEqual(a, b) {
  if (Object.is(a, b)) return true;
  if (a === null || b === null || typeof a !== "object" || typeof b !== "object") return false;
  if (ArrayBuffer.isView(a) && ArrayBuffer.isView(b)) {
    if (a.constructor !== b.constructor || a.byteLength !== b.byteLength) return false;
    const va = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
    const vb = new Uint8Array(b.buffer, b.byteOffset, b.byteLength);
    return va.every((byte, idx) => byte === vb[idx]);
  }
  if (Array.isArray(a) || Array.isArray(b)) {
    return Array.isArray(a) && Array.isArray(b) && a.length === b.length
      && a.every((item, idx) => deepEqual(item, b[idx]));
  }
  const keysA = Object.keys(a);
  const keysB = Object.keys(b);
  if (keysA.length !== keysB.length) return false;
  return keysA.every((key) => Object.hasOwn(b, key) && deepEqual(a[key], b[key]));
}

const assert = {
  ok(value, message = "Expected truthy value") {
    if (!value) throw new Error(message);
  },
  equal(actual, expected, message) {
    if (!Object.is(actual, expected)) {
      throw new Error(message ?? `Expected ${String(actual)} to equal ${String(expected)}`);
    }
  },
  deepEqual(actual, expected, message) {
    if (!deepEqual(actual, expected)) {
      throw new Error(message ?? `Values are not deep-equal`);
    }
  },
  throws(fn, pattern) {
    let threw = false;
    try {
      fn();
    } catch (err) {
      threw = true;
      const text = err instanceof Error ? err.message : String(err);
      if (pattern && !pattern.test(text)) {
        throw new Error(`Expected error "${text}" to match ${String(pattern)}`);
      }
    }
    if (!threw) throw new Error("Expected function to throw");
  },
  doesNotMatch(value, pattern) {
    if (pattern.test(value)) {
      throw new Error(`Expected text not to match ${String(pattern)}`);
    }
  },
};

const WASM_PATH = new URL(
  "../wasm/target/wasm32-unknown-unknown/release/pyoko.wasm",
  import.meta.url,
);
const PYKO_WEIGHTS_PATH = new URL("../../assets/acoustic.pyk", import.meta.url);

Deno.test("pure-JS ProfileRetargeter needs zero WASM instance and enforces validation & masking", () => {
  assert.throws(() => createRetargeter({ mappings: null }), /Invalid Pyoko profile/);
  assert.throws(() => createRetargeter("unknown"), /Unknown built-in profile/);
  assert.throws(
    () => createRetargeter({ mappings: [], extra: true }),
    /unknown profile field/,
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
  assert.deepEqual(profile.ids, ["閉口", "smile"]);
  assert.equal(profile.count, 2);
  assert.equal(profile.disposed, false);

  const values = new Float32Array(Parameters.length);
  values[Parameters.indexOf("lip_seal")] = 0.5;
  values[Parameters.indexOf("smile")] = 0.25;

  const result = profile.apply(values);
  assert.equal(result[0], 1);
  assert.equal(result[1], 0.25);

  const visited = [];
  profile.applyEach({ values }, (id, v) => visited.push([id, v]), ["mouth"]);
  assert.deepEqual(visited, [["閉口", 1], ["smile", 0.25]]);

  values.fill(0);
  assert.deepEqual(profile.toObject(values, "mouth"), { "閉口": 0, smile: 0.25 });

  // Built-in VRM vowel sum_limit and lip_seal coupling parity.
  const vrm = createRetargeter("vrm");
  const live2d = createRetargeter("live2d");
  assert.equal(vrm.ids[0], "aa");
  assert.equal(live2d.ids[0], "ParamMouthOpenY");
  const full = new Float32Array(Parameters.length);
  for (const name of ["a", "i", "u", "e", "o"]) full[Parameters.indexOf(name)] = 1;
  const vrmOut = vrm.apply(full);
  const sum = vrmOut.slice(0, 5).reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sum - 1) < 1e-6);
  full[Parameters.indexOf("lip_seal")] = 1;
  assert.deepEqual([...vrm.apply(full).slice(0, 5)], [0, 0, 0, 0, 0]);

  assert.equal(MouthNames[Mouth.neutralOpen], "neutralOpen");
  assert.equal(DialogueNames[Dialogue.speaking], "speaking");

  profile[Symbol.dispose]();
  assert.equal(profile.disposed, true);
  assert.throws(() => profile.apply({ values }), /disposed/);
  vrm.dispose();
  live2d.dispose();
});

Deno.test("worklet and protocol modules isolate zero DOM/window globals", async () => {
  const protocolSrc = await Deno.readTextFile(new URL("./protocol.mjs", import.meta.url));
  const workletSrc = await Deno.readTextFile(new URL("./pyoko-worklet.mjs", import.meta.url));
  assert.doesNotMatch(workletSrc, /^\s*import\b/m);
  assert.doesNotMatch(workletSrc, /pyoko\.mjs/);
  assert.doesNotMatch(protocolSrc, /window|document|AudioWorkletNode|fetch/);
});

Deno.test("package exports resolve pyoko/pyoko.wasm and zero-arg loadPyokoWasm compiles it", async () => {
  const expectedHref = new URL("./pyoko.wasm", import.meta.url).href;
  assert.equal(import.meta.resolve("pyoko/pyoko.wasm"), expectedHref);

  const module = await loadPyokoWasm();
  assert.ok(module instanceof WebAssembly.Module);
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

  assert.equal(mockSinkGain.gain.value, 0);
  assert.deepEqual(connections, [
    ["input", mockNode],
    ["sink", mockDest],
    ["node", mockSinkGain],
  ]);

  mockContext.state = "closed";
  await engine.dispose();
  assert.equal(engine.disposed, true);
  assert.ok(disconnections.includes("node"));
  assert.ok(disconnections.includes("sink"));
});

Deno.test("PyokoProcessor posts ready on valid options and error on invalid weights", async () => {
  const module = await loadPyokoWasm(await Deno.readFile(WASM_PATH));
  let Processor = null;
  const posted = [];
  class MockWorkletProcessor {
    constructor() {
      this.port = {
        onmessage: null,
        postMessage(msg) {
          posted.push(msg);
        },
      };
    }
  }
  const prevBase = globalThis.AudioWorkletProcessor;
  const prevReg = globalThis.registerProcessor;
  const prevRate = globalThis.sampleRate;
  globalThis.AudioWorkletProcessor = MockWorkletProcessor;
  globalThis.registerProcessor = (_name, cls) => {
    Processor = cls;
  };
  globalThis.sampleRate = 48_000;
  try {
    await import(`./pyoko-worklet.mjs?handshake=${Date.now()}`);
    assert.ok(Processor);

    const okProc = new Processor({
      processorOptions: { module, frontend: 1, persona: 0 },
    });
    assert.deepEqual(posted.at(-1), { kind: "ready" });
    okProc.port.onmessage({ data: { kind: "dispose" } });

    assert.throws(
      () =>
        new Processor({
          processorOptions: {
            module,
            frontend: 1,
            persona: 0,
            weightsBytes: new Uint8Array([1, 2, 3]),
          },
        }),
      /PYKO weights payload/,
    );
    const errMsg = posted.at(-1);
    assert.equal(errMsg.kind, "error");
    assert.equal(typeof errMsg.message, "string");
    assert.ok(errMsg.message.length > 0);
  } finally {
    globalThis.AudioWorkletProcessor = prevBase;
    globalThis.registerProcessor = prevReg;
    globalThis.sampleRate = prevRate;
  }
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
  assert.equal(frames.length, 100);
  assert.equal(frames[0].tick, 1);
  assert.equal(frames[0].seconds, 0.01);
  assert.equal(frames[99].tick, 100);
  assert.equal(frames[99].seconds, 1);
  assert.ok(frames.some((f) => f.dialogueName === "speaking"));
  assert.ok(frames.some((f) => f.values[Parameters.indexOf("jaw_open")] > 0.15));

  analyzer[Symbol.dispose]();
  assert.equal(analyzer.disposed, true);
  assert.throws(() => analyzer.push(pcm), /disposed/);

  // Direct standalone WASM ABI error handling without C FFI dependency.
  const api = new WebAssembly.Instance(module).exports;
  assert.equal(api.engine_push(0, 128), -1);
  const badPtr = api.wasm_alloc(4);
  new Uint8Array(api.memory.buffer, badPtr, 4).set(new TextEncoder().encode("PYK6"));
  assert.equal(api.engine_create_with_weights(16_000, badPtr, 4, 0), 0);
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
  assert.deepEqual(events, [{ tick: 5, mouth: Mouth.a, mouthName: "a" }]);

  const applied = {};
  engine.applyProfile(
    (id, value) => {
      applied[id] = value;
    },
    Tracks.all,
    0,
  );
  assert.equal(applied.ParamEyeLOpen, 1);

  engine.partner(true);
  assert.equal(posted.at(-1).event, 5);

  await engine[Symbol.asyncDispose]();
  assert.equal(engine.disposed, true);
  assert.equal(disconnected, true);
});

Deno.test("PyokoProcessor defaults passthrough to true and respects explicit false", async () => {
  const module = await loadPyokoWasm(await Deno.readFile(WASM_PATH));
  let Processor = null;
  class MockWorkletProcessor {
    constructor() {
      this.port = { onmessage: null, postMessage() {} };
    }
  }
  const prev = {
    AudioWorkletProcessor: globalThis.AudioWorkletProcessor,
    registerProcessor: globalThis.registerProcessor,
    sampleRate: globalThis.sampleRate,
    currentFrame: globalThis.currentFrame,
  };
  globalThis.AudioWorkletProcessor = MockWorkletProcessor;
  globalThis.registerProcessor = (_name, cls) => {
    Processor = cls;
  };
  globalThis.sampleRate = 16_000;
  globalThis.currentFrame = 0;

  try {
    await import("pyoko/worklet");
    assert.ok(Processor);

    const input = new Float32Array(128).fill(0.25);
    const outDefault = new Float32Array(128);
    const procDefault = new Processor({
      processorOptions: { module, frontend: 1, persona: 0 },
    });
    procDefault.process([[input]], [[outDefault]]);
    assert.deepEqual(outDefault, input);
    procDefault.port.onmessage({ data: { kind: "dispose" } });

    const outMuted = new Float32Array(128);
    const procMuted = new Processor({
      processorOptions: { module, frontend: 1, persona: 0, passthrough: false },
    });
    procMuted.process([[input]], [[outMuted]]);
    assert.deepEqual(outMuted, new Float32Array(128));
    procMuted.port.onmessage({ data: { kind: "dispose" } });
  } finally {
    globalThis.AudioWorkletProcessor = prev.AudioWorkletProcessor;
    globalThis.registerProcessor = prev.registerProcessor;
    globalThis.sampleRate = prev.sampleRate;
    globalThis.currentFrame = prev.currentFrame;
  }
});
