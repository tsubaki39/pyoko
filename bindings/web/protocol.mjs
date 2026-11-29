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

export const PARAMETER_MINS = Object.freeze(
  Object.fromEntries(Parameters.map((name) => [
    name,
    name === "head_pitch" || name === "head_yaw" ? -1 : 0,
  ])),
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
export const DialogueNames = Object.freeze([
  "listening",
  "thinking",
  "speaking",
  "recovering",
]);
export const Tracks = Object.freeze({ mouth: 1, face: 2, body: 4, all: 7 });
export const PROTOCOL_VERSION = 1;

const VALUES_WORD = 2;
const MOUTH_WORD = VALUES_WORD + Parameters.length;
const LEVEL_WORD = MOUTH_WORD + 3;
const FRAME_WORDS = LEVEL_WORD + 1;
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
  if (typeof value === "string" && Object.hasOwn(table, value)) {
    return table[value];
  }
  throw new RangeError(`Invalid Pyoko ${label}: ${String(value)}`);
}

export function resolveTracks(tracks = Tracks.all) {
  if (typeof tracks === "string") {
    if (Object.hasOwn(Tracks, tracks)) return Tracks[tracks];
    throw new RangeError(`Invalid Pyoko track name: ${tracks}`);
  }
  if (Array.isArray(tracks)) {
    let mask = 0;
    for (const name of tracks) {
      if (typeof name !== "string" || !Object.hasOwn(Tracks, name)) {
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

export function createFrame() {
  return {
    tick: 0,
    seconds: 0,
    volume: 0,
    weights: Object.fromEntries(Parameters.map((name) => [name, 0])),
    mouth: "closed",
    eyesClosed: false,
    dialogue: "listening",
  };
}

export function decodeTick(words, offset) {
  return (words[offset] >>> 0) + (words[offset + 1] >>> 0) * 0x100000000;
}

function writeState(words, offset, frame) {
  frame.tick = decodeTick(words, offset);
  frame.mouth = MouthNames[words[offset + MOUTH_WORD]] ?? "closed";
  frame.eyesClosed = words[offset + MOUTH_WORD + 1] !== 0;
  frame.dialogue = DialogueNames[words[offset + MOUTH_WORD + 2]] ?? "listening";
}

export function writeFrameWordSlice(words, floats, offset, frame) {
  for (let i = 0; i < Parameters.length; i++) {
    frame.weights[Parameters[i]] = floats[offset + VALUES_WORD + i];
  }
  writeState(words, offset, frame);
  frame.seconds = frame.tick / 100;
  frame.volume = floats[offset + LEVEL_WORD];
  return frame;
}

export function writePairToFrame(pair, valuesView, audioRelativeSeconds, frame) {
  const first = decodeTick(pair, 0);
  const last = decodeTick(pair, FRAME_WORDS);
  const time = audioRelativeSeconds >= last / 100
    ? last
    : Math.max(first, audioRelativeSeconds * 100);
  const mix = first === last ? 1 : (time - first) / (last - first);
  for (let i = 0; i < Parameters.length; i++) {
    const index = VALUES_WORD + i;
    frame.weights[Parameters[i]] = valuesView[index]
      + (valuesView[FRAME_WORDS + index] - valuesView[index]) * mix;
  }
  writeState(pair, mix === 1 ? FRAME_WORDS : 0, frame);
  frame.seconds = time / 100;
  const level = valuesView[LEVEL_WORD];
  frame.volume = level + (valuesView[FRAME_WORDS + LEVEL_WORD] - level) * mix;
  return frame;
}
