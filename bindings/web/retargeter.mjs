import { clampUnit, PARAMETER_MINS, resolveTracks, Tracks } from "./protocol.mjs";

const MAPPING_KEYS = new Set(["id", "track", "terms", "offset", "min", "max"]);
const TERM_KEYS = new Set(["source", "scale"]);
const COUPLING_KEYS = new Set(["target", "driver", "strength"]);
const SUM_LIMIT_KEYS = new Set(["targets", "limit"]);
const SPEC_KEYS = new Set(["mappings", "couplings", "sum_limits"]);
const vowelIndices = new Map([["a", 0], ["i", 1], ["u", 2], ["e", 3], ["o", 4]]);

function lipSyncJaw(frame) {
  const f32 = Math.fround;
  const voice = f32(clampUnit(frame.voice));
  const a = f32(clampUnit(frame.vowels[0]));
  const e = f32(clampUnit(frame.vowels[3]));
  const o = f32(clampUnit(frame.vowels[4]));
  const breath = f32(clampUnit(frame.breath));
  const closure = f32(clampUnit(frame.closure));
  const vowels = f32(f32(0.55) * a);
  const opening = f32(f32(f32(0.44) * voice) + vowels);
  const roundedVowels = f32(f32(0.26) * f32(e + o));
  const jaw = f32(f32(opening + roundedVowels) + f32(f32(0.4) * breath));
  return f32(jaw * f32(1 - f32(f32(0.9) * closure)));
}

function freezePreset(value) {
  if (value !== null && typeof value === "object") {
    for (const entry of Object.values(value)) freezePreset(entry);
    Object.freeze(value);
  }
  return value;
}

export const LIVE2D_PROFILE = freezePreset({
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
  return freezePreset({
    mappings,
    couplings: vowels.map((id) => ({ target: id, driver: "lip_seal", strength: 1 })),
    sum_limits: [{ targets: [...vowels], limit: 1 }],
  });
}

export const VRM0_PROFILE = vrmProfile(CANONICAL_VOWELS, "joy", false);
export const VRM1_PROFILE = vrmProfile(["aa", "ih", "ou", "ee", "oh"], "happy", true);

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
    const { id, track, terms } = raw;
    const offset = profileNumber(raw.offset);
    const min = profileNumber(raw.min);
    const max = profileNumber(raw.max);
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
      || !Number.isFinite(Math.fround(max - min))
    ) {
      throw new RangeError(`Invalid Pyoko profile: invalid range for destination '${id}'`);
    }
    if (!Array.isArray(terms)) {
      throw new TypeError(`Invalid Pyoko profile: terms for '${id}' must be an array`);
    }
    const compiledTerms = terms.map((term) => {
      assertKnownKeys(term, TERM_KEYS, "term");
      if (typeof term.source !== "string" || !Object.hasOwn(PARAMETER_MINS, term.source)) {
        throw new RangeError(
          `Invalid Pyoko profile: unknown source parameter '${String(term.source)}'`,
        );
      }
      const scale = profileNumber(term.scale);
      if (!Number.isFinite(scale)) {
        throw new RangeError(`Invalid Pyoko profile: non-finite scale on '${id}'`);
      }
      return { source: term.source, scale };
    });
    indexById.set(id, idx);
    return {
      id,
      trackBit: Tracks[track],
      terms: compiledTerms,
      offset,
      min,
      max,
    };
  });

  const couplings = profileList(spec, "couplings").map((c) => {
    assertKnownKeys(c, COUPLING_KEYS, "coupling");
    if (typeof c.target !== "string" || !indexById.has(c.target)) {
      throw new RangeError(
        `Invalid Pyoko profile: unknown coupling destination '${String(c.target)}'`,
      );
    }
    if (typeof c.driver !== "string" || !Object.hasOwn(PARAMETER_MINS, c.driver)) {
      throw new RangeError(`Invalid Pyoko profile: unknown coupling driver '${String(c.driver)}'`);
    }
    const strength = profileNumber(c.strength);
    if (!Number.isFinite(strength) || strength < 0 || strength > 1) {
      throw new RangeError(`Invalid Pyoko profile: invalid coupling strength for '${c.target}'`);
    }
    return {
      index: indexById.get(c.target),
      driver: c.driver,
      strength,
    };
  });

  const sumLimits = profileList(spec, "sum_limits").map((g) => {
    assertKnownKeys(g, SUM_LIMIT_KEYS, "sum_limit");
    const limit = profileNumber(g.limit);
    if (
      !Number.isFinite(limit) || limit < 0 || !Array.isArray(g.targets)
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
    return { indices, limit };
  });

  return { mappings, couplings, sumLimits };
}

function profileNumber(value) {
  return typeof value === "number" ? Math.fround(value) : NaN;
}

function profileList(spec, key) {
  const value = spec[key];
  if (value === undefined) return [];
  if (!Array.isArray(value)) {
    throw new TypeError(`Invalid Pyoko profile: ${key} must be an array`);
  }
  return value;
}

/** Pure-JS canonical parameter retargeter matching Rust `pyoko::profile::Profile`. */
export class Profile {
  #ids;
  #mappings;
  #couplings;
  #sumLimits;
  #scratch;
  #mask;

  constructor(compiled, tracks) {
    this.#mappings = compiled.mappings;
    this.#couplings = compiled.couplings;
    this.#sumLimits = compiled.sumLimits;
    this.#mask = resolveTracks(tracks);
    this.#ids = Object.freeze(
      compiled.mappings.filter((m) => m.trackBit & this.#mask).map((m) => m.id),
    );
    this.#scratch = new Float32Array(compiled.mappings.length);
  }

  static prepare(spec, { tracks = "all" } = {}) {
    return new Profile(compileProfile(spec), tracks);
  }

  static fromJson(json, options) {
    return Profile.prepare(JSON.parse(json), options);
  }

  static live2d(options) {
    return Profile.prepare(LIVE2D_PROFILE, options);
  }

  static vrm0(options) {
    return Profile.prepare(VRM0_PROFILE, options);
  }

  static vrm1(options) {
    return Profile.prepare(VRM1_PROFILE, options);
  }

  get ids() {
    return this.#ids;
  }

  #evaluate(valueFor, mask, result) {
    const source = (name) => {
      const v = valueFor(name);
      return Number.isFinite(v) ? clamp(Math.fround(v), PARAMETER_MINS[name], 1) : 0;
    };

    for (let i = 0; i < this.#mappings.length; i++) {
      const m = this.#mappings[i];
      if ((mask & m.trackBit) === 0) continue;
      let sum = m.offset;
      for (let t = 0; t < m.terms.length; t++) {
        const term = m.terms[t];
        sum += term.scale * source(term.source);
      }
      result[i] = clamp(Math.fround(sum), m.min, m.max);
    }

    for (let i = 0; i < this.#couplings.length; i++) {
      const { index, driver, strength } = this.#couplings[i];
      const m = this.#mappings[index];
      if ((mask & m.trackBit) === 0) continue;
      const level = Math.max(0, source(driver));
      const range = Math.fround(m.max - m.min);
      const reduction = Math.fround(Math.fround(range * strength) * level);
      const ceiling = Math.fround(m.max - reduction);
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
            result[idx] -= Math.fround(Math.max(0, result[idx]) * Math.fround(1 - scale));
          }
        }
      }
    }
  }

  apply(frame, write) {
    const mask = this.#mask & Tracks.mouth;
    if (!mask) return;
    const jaw = lipSyncJaw(frame);
    const { vowels, closure, breath } = frame;
    this.#apply(mask, (name) => {
      switch (name) {
        case "jaw_open":
          return jaw;
        case "lip_seal":
          return closure;
        case "breath":
          return breath;
        default:
          return vowels[vowelIndices.get(name)];
      }
    }, write);
  }

  applyAnimator({ weights }, write) {
    this.#apply(this.#mask, (name) => weights[name], write);
  }

  #apply(mask, valueFor, write) {
    if (!mask) return;
    const result = this.#scratch ?? new Float32Array(this.#mappings.length);
    this.#scratch = null;
    try {
      this.#evaluate(valueFor, mask, result);
      for (let i = 0; i < this.#mappings.length; i++) {
        const { id, trackBit } = this.#mappings[i];
        if (trackBit & mask) write(id, result[i]);
      }
    } finally {
      this.#scratch = result;
    }
  }

  map(frame, into = {}) {
    const write = (id, value) => {
      if (id === "__proto__") {
        Object.defineProperty(into, id, {
          value,
          writable: true,
          enumerable: true,
          configurable: true,
        });
      } else {
        into[id] = value;
      }
    };
    if (frame.weights) this.applyAnimator(frame, write);
    else this.apply(frame, write);
    return into;
  }
}
