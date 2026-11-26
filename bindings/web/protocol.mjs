export const Parameters = Object.freeze([
  "jaw_open",
  "lip_seal",
  "a",
  "i",
  "u",
  "e",
  "o",
  "smile",
  "brow_raise",
  "brow_furrow",
  "blink",
  "breath",
  "head_pitch",
  "head_yaw",
  "eye_wide",
]);

export const PARAMETER_INDEX = Object.freeze(
  Object.fromEntries(Parameters.map((name, index) => [name, index])),
);

export const PARAMETER_MINS = Object.freeze(
  Parameters.map((name) => (name === "head_pitch" || name === "head_yaw" ? -1 : 0)),
);

export const Frontend = Object.freeze({ micro: 0, dsp: 1 });
export const Persona = Object.freeze({ balanced: 0, lively: 1, reserved: 2 });

export const DialogueEvent = Object.freeze({
  automatic: 0,
  listen: 1,
  think: 2,
  speak: 3,
  interrupt: 4,
  partnerStarted: 5,
  partnerStopped: 6,
});

export const MouthNames = Object.freeze([
  "closed",
  "neutralOpen",
  "a",
  "i",
  "u",
  "e",
  "o",
]);
export const Mouth = Object.freeze({
  closed: 0,
  neutralOpen: 1,
  a: 2,
  i: 3,
  u: 4,
  e: 5,
  o: 6,
});

export const DialogueNames = Object.freeze([
  "listening",
  "thinking",
  "speaking",
  "recovering",
]);
export const Dialogue = Object.freeze({
  listening: 0,
  thinking: 1,
  speaking: 2,
  recovering: 3,
});

export const Tracks = Object.freeze({ mouth: 1, face: 2, body: 4, all: 7 });

const VALUES_WORD = 2;
const MOUTH_WORD = VALUES_WORD + Parameters.length;
const FRAME_WORDS = MOUTH_WORD + 3;
const PAIR_WORDS = FRAME_WORDS * 2;
const PAIR_START = 1;
const ORIGIN_WORD = PAIR_START + PAIR_WORDS;
const STARTED_WORD = ORIGIN_WORD + 2;

export const WORKLET_LAYOUT = Object.freeze({
  VALUES_WORD,
  MOUTH_WORD,
  FRAME_WORDS,
  PAIR_WORDS,
  PAIR_START,
  ORIGIN_WORD,
  STARTED_WORD,
  CAPACITY: 4096,
});

export function resolveEnum(value, table, label) {
  if (
    typeof value === "number" && Number.isInteger(value) && Object.values(table).includes(value)
  ) {
    return value;
  }
  if (typeof value === "string" && value in table) {
    return table[value];
  }
  throw new RangeError(`Invalid Pyoko ${label}: ${String(value)}`);
}

export function resolveTracks(tracks = Tracks.all) {
  if (typeof tracks === "number") return tracks & Tracks.all;
  if (typeof tracks === "string") {
    if (tracks in Tracks) return Tracks[tracks];
    throw new RangeError(`Invalid Pyoko track name: ${tracks}`);
  }
  if (Array.isArray(tracks)) {
    let mask = 0;
    for (const name of tracks) {
      if (typeof name !== "string" || !(name in Tracks)) {
        throw new RangeError(`Invalid Pyoko track name: ${String(name)}`);
      }
      mask |= Tracks[name];
    }
    return mask;
  }
  throw new RangeError(`Invalid Pyoko tracks mask: ${String(tracks)}`);
}

export function clampUnit(value) {
  return Number.isFinite(value) ? Math.max(0, Math.min(1, value)) : 0;
}

export function createFrameView() {
  const frame = {
    tick: 0,
    values: new Float32Array(Parameters.length),
    mouth: 0,
    eyesClosed: false,
    dialogue: 0,
    get seconds() {
      return frame.tick * 0.01;
    },
    get mouthName() {
      return MouthNames[frame.mouth] ?? "closed";
    },
    get dialogueName() {
      return DialogueNames[frame.dialogue] ?? "listening";
    },
  };
  return frame;
}

export function decodeTick(words, offset) {
  return (words[offset] >>> 0) + (words[offset + 1] >>> 0) * 0x100000000;
}

export function writeFrameWordSlice(words, floats, wordOffset, target) {
  target.tick = decodeTick(words, wordOffset);
  for (let i = 0; i < Parameters.length; i++) {
    target.values[i] = floats[wordOffset + VALUES_WORD + i];
  }
  target.mouth = words[wordOffset + MOUTH_WORD];
  target.eyesClosed = words[wordOffset + MOUTH_WORD + 1] !== 0;
  target.dialogue = words[wordOffset + MOUTH_WORD + 2];
  return target;
}

export function writePairToFrame(pair, valuesView, audioRelativeSeconds, frame) {
  const first = decodeTick(pair, 0);
  const last = decodeTick(pair, FRAME_WORDS);
  const time = audioRelativeSeconds * 100;
  const mix = first === last || audioRelativeSeconds >= last * 0.01
    ? 1
    : Number.isFinite(time)
    ? Math.max(0, Math.min(1, (time - first) / (last - first)))
    : 0;
  for (let i = 0; i < Parameters.length; i++) {
    const index = VALUES_WORD + i;
    frame.values[i] = valuesView[index]
      + (valuesView[FRAME_WORDS + index] - valuesView[index]) * mix;
  }
  const offset = mix === 1 ? FRAME_WORDS : 0;
  frame.tick = offset ? last : first;
  frame.mouth = pair[offset + MOUTH_WORD];
  frame.eyesClosed = pair[offset + MOUTH_WORD + 1] !== 0;
  frame.dialogue = pair[offset + MOUTH_WORD + 2];
  return frame;
}
