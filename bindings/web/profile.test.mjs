import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { createRetargeter, Parameters, Tracks } from "./pyoko.mjs";

test("WASM accepts UTF-8 custom profiles and can reuse their result buffers", async () => {
  const wasm = new URL("../../target/wasm32-unknown-unknown/release/pyoko_c.wasm", import.meta.url);
  const module = await WebAssembly.compile(await readFile(wasm));
  const spec = {
    mappings: [{ id: "閉口", track: "mouth", terms: [{ source: "lip_seal", scale: 2 }],
      min: 0, max: 1, offset: 0 }],
  };
  assert.throws(() => createRetargeter(module, { mappings: null }), /Invalid Pyoko profile/);
  const profile = createRetargeter(module, spec);
  assert.deepEqual(profile.ids, ["閉口"]);
  const values = new Float32Array(Parameters.length);
  values[Parameters.indexOf("lip_seal")] = 0.5;
  const result = profile.apply({ values });
  assert.equal(result[0], 1);
  values.fill(0);
  assert.equal(profile.apply({ values }, Tracks.face), result);
  assert.equal(result[0], 1);
  profile.apply({ values }, Tracks.mouth);
  assert.equal(result[0], 0);
  profile.dispose();
  assert.throws(() => profile.apply({ values }), /Invalid retargeter/);
});

test("WASM shares one instance safely across concurrent profiles", async () => {
  const wasm = new URL("../../target/wasm32-unknown-unknown/release/pyoko_c.wasm", import.meta.url);
  const module = await WebAssembly.compile(await readFile(wasm));
  const vrm = createRetargeter(module, "vrm");
  const live2d = createRetargeter(module, "live2d");
  const values = new Float32Array(Parameters.length);
  values[Parameters.indexOf("jaw_open")] = 0.5;
  values[Parameters.indexOf("a")] = 0.8;
  const vrmOut = vrm.apply({ values });
  const l2dOut = live2d.apply({ values });
  assert.equal(vrm.ids[0], "aa");
  assert.equal(live2d.ids[0], "ParamMouthOpenY");
  assert.equal(vrmOut[0], 1);
  assert.equal(l2dOut[0], 0.5);
  vrm.dispose();
  live2d.dispose();
});
