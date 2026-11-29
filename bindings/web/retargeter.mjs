import { PARAMETER_INDEX, PARAMETER_MINS, Parameters, resolveTracks, Tracks } from "./protocol.mjs";

const MAPPING_KEYS = new Set(["id", "track", "terms", "offset", "min", "max"]);
const TERM_KEYS = new Set(["source", "scale"]);
const COUPLING_KEYS = new Set(["target", "driver", "strength"]);
const SUM_LIMIT_KEYS = new Set(["targets", "limit"]);
const SPEC_KEYS = new Set(["mappings", "couplings", "sum_limits"]);

export const LIVE2D_PROFILE = Object.freeze({
  mappings: [
    {
      id: "ParamMouthOpenY",
      track: "mouth",
      terms: [{ source: "jaw_open", scale: 1 }],
      offset: 0,
      min: 0,
      max: 1,
    },
    {
      id: "ParamMouthForm",
      track: "mouth",
      terms: [
        { source: "i", scale: 1 },
        { source: "e", scale: 0.55 },
        { source: "u", scale: -1 },
        { source: "o", scale: -0.75 },
        { source: "smile", scale: 0.5 },
      ],
      offset: 0,
      min: -1,
      max: 1,
    },
    {
      id: "ParamEyeLOpen",
      track: "face",
      terms: [{ source: "blink", scale: -1 }, { source: "eye_wide", scale: 0.12 }],
      offset: 1,
      min: 0,
      max: 1,
    },
    {
      id: "ParamEyeROpen",
      track: "face",
      terms: [{ source: "blink", scale: -1 }, { source: "eye_wide", scale: 0.12 }],
      offset: 1,
      min: 0,
      max: 1,
    },
    {
      id: "ParamBrowLY",
      track: "face",
      terms: [{ source: "brow_raise", scale: 1 }, { source: "brow_furrow", scale: -0.65 }],
      offset: 0,
      min: -1,
      max: 1,
    },
    {
      id: "ParamBrowRY",
      track: "face",
      terms: [{ source: "brow_raise", scale: 1 }, { source: "brow_furrow", scale: -0.65 }],
      offset: 0,
      min: -1,
      max: 1,
    },
    {
      id: "ParamAngleY",
      track: "body",
      terms: [{ source: "head_pitch", scale: 30 }],
      offset: 0,
      min: -30,
      max: 30,
    },
    {
      id: "ParamAngleX",
      track: "body",
      terms: [{ source: "head_yaw", scale: 30 }],
      offset: 0,
      min: -30,
      max: 30,
    },
    {
      id: "ParamBreath",
      track: "body",
      terms: [{ source: "breath", scale: 1 }],
      offset: 0,
      min: 0,
      max: 1,
    },
  ],
  couplings: [{ target: "ParamMouthOpenY", driver: "lip_seal", strength: 1 }],
  sum_limits: [],
});

const CANONICAL_VOWELS = ["a", "i", "u", "e", "o"];

function vrmProfile(vowels, smileId, includeSurprise) {
  const mappings = [
    ...vowels.map((id, idx) => ({
      id,
      track: "mouth",
      terms: [{ source: CANONICAL_VOWELS[idx], scale: 1.25 }],
      offset: 0,
      min: 0,
      max: 1,
    })),
    {
      id: "blink",
      track: "face",
      terms: [{ source: "blink", scale: 1 }],
      offset: 0,
      min: 0,
      max: 1,
    },
    {
      id: smileId,
      track: "face",
      terms: [{ source: "smile", scale: 1 }],
      offset: 0,
      min: 0,
      max: 1,
    },
  ];
  if (includeSurprise) {
    mappings.push({
      id: "surprised",
      track: "face",
      terms: [{ source: "eye_wide", scale: 0.8 }, { source: "brow_raise", scale: 0.2 }],
      offset: 0,
      min: 0,
      max: 1,
    });
  }
  mappings.push(
    {
      id: "head.pitch",
      track: "body",
      terms: [{ source: "head_pitch", scale: 22.5 }],
      offset: 0,
      min: -45,
      max: 45,
    },
    {
      id: "head.yaw",
      track: "body",
      terms: [{ source: "head_yaw", scale: 22.5 }],
      offset: 0,
      min: -45,
      max: 45,
    },
  );
  return Object.freeze({
    mappings,
    couplings: vowels.map((id) => ({ target: id, driver: "lip_seal", strength: 1 })),
    sum_limits: [{ targets: [...vowels], limit: 1 }],
  });
}

export const VRM0_PROFILE = vrmProfile(CANONICAL_VOWELS, "joy", false);
export const VRM_PROFILE = vrmProfile(["aa", "ih", "ou", "ee", "oh"], "happy", true);
export const VRM1_PROFILE = VRM_PROFILE;

function assertKnownKeys(obj, allowed, kind) {
  if (!obj || typeof obj !== "object" || Array.isArray(obj)) {
    throw new TypeError(`Invalid Pyoko profile: expected object for ${kind}`);
  }
  for (const key of Object.keys(obj)) {
    if (!allowed.has(key)) {
      throw new TypeError(`Invalid Pyoko profile: unknown ${kind} field '${key}'`);
    }
  }
}

function clamp(value, min, max) {
  return value < min ? min : value > max ? max : value;
}

function compileProfile(spec) {
  assertKnownKeys(spec, SPEC_KEYS, "profile");
  if (!Array.isArray(spec.mappings)) {
    throw new TypeError("Invalid Pyoko profile: mappings must be an array");
  }

  const indexById = new Map();
  const mappings = spec.mappings.map((raw, idx) => {
    assertKnownKeys(raw, MAPPING_KEYS, "mapping");
    const { id, track, terms, offset, min, max } = raw;
    if (typeof id !== "string" || id.length === 0 || indexById.has(id)) {
      throw new RangeError(
        `Invalid Pyoko profile: invalid or duplicate destination '${String(id)}'`,
      );
    }
    if (track !== "mouth" && track !== "face" && track !== "body") {
      throw new RangeError(`Invalid Pyoko profile: unknown track '${String(track)}'`);
    }
    if (
      !Number.isFinite(min) || !Number.isFinite(max) || !Number.isFinite(offset) || min > max
      || !Number.isFinite(max - min)
    ) {
      throw new RangeError(`Invalid Pyoko profile: invalid range for destination '${id}'`);
    }
    if (!Array.isArray(terms)) {
      throw new TypeError(`Invalid Pyoko profile: terms for '${id}' must be an array`);
    }
    const compiledTerms = terms.map((term) => {
      assertKnownKeys(term, TERM_KEYS, "term");
      if (typeof term.source !== "string" || !(term.source in PARAMETER_INDEX)) {
        throw new RangeError(
          `Invalid Pyoko profile: unknown source parameter '${String(term.source)}'`,
        );
      }
      if (!Number.isFinite(term.scale)) {
        throw new RangeError(`Invalid Pyoko profile: non-finite scale on '${id}'`);
      }
      return { sourceIdx: PARAMETER_INDEX[term.source], scale: Math.fround(term.scale) };
    });
    indexById.set(id, idx);
    return {
      id,
      trackBit: Tracks[track],
      terms: compiledTerms,
      offset: Math.fround(offset),
      min: Math.fround(min),
      max: Math.fround(max),
    };
  });

  const couplings = (spec.couplings ?? []).map((c) => {
    assertKnownKeys(c, COUPLING_KEYS, "coupling");
    if (typeof c.target !== "string" || !indexById.has(c.target)) {
      throw new RangeError(
        `Invalid Pyoko profile: unknown coupling destination '${String(c.target)}'`,
      );
    }
    if (typeof c.driver !== "string" || !(c.driver in PARAMETER_INDEX)) {
      throw new RangeError(`Invalid Pyoko profile: unknown coupling driver '${String(c.driver)}'`);
    }
    if (!Number.isFinite(c.strength) || c.strength < 0 || c.strength > 1) {
      throw new RangeError(`Invalid Pyoko profile: invalid coupling strength for '${c.target}'`);
    }
    return {
      index: indexById.get(c.target),
      driverIdx: PARAMETER_INDEX[c.driver],
      strength: Math.fround(c.strength),
    };
  });

  const sumLimits = (spec.sum_limits ?? []).map((g) => {
    assertKnownKeys(g, SUM_LIMIT_KEYS, "sum_limit");
    if (
      !Number.isFinite(g.limit) || g.limit < 0 || !Array.isArray(g.targets)
      || g.targets.length === 0
    ) {
      throw new RangeError("Invalid Pyoko profile: invalid destination sum limit");
    }
    const seen = new Set();
    const indices = g.targets.map((id) => {
      if (typeof id !== "string" || !indexById.has(id)) {
        throw new RangeError(
          `Invalid Pyoko profile: unknown sum-limit destination '${String(id)}'`,
        );
      }
      const idx = indexById.get(id);
      if (mappings[idx].min > 0 || seen.has(idx)) {
        throw new RangeError(`Invalid Pyoko profile: invalid sum-limit destination '${id}'`);
      }
      seen.add(idx);
      return idx;
    });
    return { indices, limit: Math.fround(g.limit) };
  });

  return { mappings, couplings, sumLimits };
}

/** Pure-JS canonical parameter retargeter matching Rust `pyoko::profile::Profile`. */
export class ProfileRetargeter {
  #ids;
  #mappings;
  #couplings;
  #sumLimits;
  #result;
  #disposed = false;

  constructor(spec = "live2d") {
    let resolved;
    if (typeof spec === "string") {
      if (spec === "live2d") resolved = LIVE2D_PROFILE;
      else if (spec === "vrm0") resolved = VRM0_PROFILE;
      else if (spec === "vrm" || spec === "vrm1") resolved = VRM_PROFILE;
      else throw new RangeError(`Unknown built-in profile: ${spec}`);
    } else {
      resolved = spec;
    }
    const compiled = compileProfile(resolved);
    this.#mappings = compiled.mappings;
    this.#couplings = compiled.couplings;
    this.#sumLimits = compiled.sumLimits;
    this.#ids = Object.freeze(compiled.mappings.map((m) => m.id));
    this.#result = new Float32Array(compiled.mappings.length);
  }

  get ids() {
    return this.#ids;
  }

  get count() {
    return this.#ids.length;
  }

  get disposed() {
    return this.#disposed;
  }

  apply(frameOrValues, tracks = Tracks.all, out) {
    if (this.#disposed) {
      throw new Error("Pyoko retargeter has been disposed");
    }
    const raw = frameOrValues instanceof Float32Array ? frameOrValues : frameOrValues?.values;
    if (!raw || raw.length !== Parameters.length) {
      throw new RangeError(`Expected ${Parameters.length} canonical parameter values`);
    }
    const mask = resolveTracks(tracks);
    const result = this.#result;
    const source = (idx) => {
      const v = raw[idx];
      return Number.isFinite(v) ? clamp(Math.fround(v), PARAMETER_MINS[idx], 1) : 0;
    };

    for (let i = 0; i < this.#mappings.length; i++) {
      const m = this.#mappings[i];
      if ((mask & m.trackBit) === 0) continue;
      let sum = m.offset;
      for (let t = 0; t < m.terms.length; t++) {
        const term = m.terms[t];
        sum += term.scale * source(term.sourceIdx);
      }
      result[i] = clamp(Math.fround(sum), m.min, m.max);
    }

    for (let i = 0; i < this.#couplings.length; i++) {
      const { index, driverIdx, strength } = this.#couplings[i];
      const m = this.#mappings[index];
      if ((mask & m.trackBit) === 0) continue;
      const driver = Math.max(0, source(driverIdx));
      const ceiling = Math.fround(m.max - (m.max - m.min) * strength * driver);
      result[index] = Math.min(result[index], Math.max(ceiling, m.min));
    }

    for (let i = 0; i < this.#sumLimits.length; i++) {
      const { indices, limit } = this.#sumLimits[i];
      let total = 0;
      for (let k = 0; k < indices.length; k++) {
        const idx = indices[k];
        if ((mask & this.#mappings[idx].trackBit) !== 0) {
          total += Math.max(0, result[idx]);
        }
      }
      if (total > limit) {
        const scale = Math.fround(limit / total);
        for (let k = 0; k < indices.length; k++) {
          const idx = indices[k];
          if ((mask & this.#mappings[idx].trackBit) !== 0) {
            result[idx] -= Math.max(0, result[idx]) * (1 - scale);
          }
        }
      }
    }

    if (out) {
      out.set(result);
      return out;
    }
    return result;
  }

  applyEach(frameOrValues, visitor, tracks = Tracks.all) {
    const values = this.apply(frameOrValues, tracks);
    for (let i = 0; i < this.#ids.length; i++) {
      visitor(this.#ids[i], values[i], i);
    }
  }

  toObject(frameOrValues, tracks = Tracks.all, target = {}) {
    const values = this.apply(frameOrValues, tracks);
    for (let i = 0; i < this.#ids.length; i++) {
      target[this.#ids[i]] = values[i];
    }
    return target;
  }

  dispose() {
    this.#disposed = true;
  }

  [Symbol.dispose]() {
    this.dispose();
  }
}

export function createRetargeter(spec = "live2d") {
  return new ProfileRetargeter(spec);
}
