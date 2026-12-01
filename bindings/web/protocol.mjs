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
export const PROTOCOL_VERSION = 4;
const PartialTick = Object.freeze({ keep: 0, pad: 1, discard: 2 });

const VALUES_WORD = 2;
const MOUTH_WORD = VALUES_WORD + Parameters.length;
const LEVEL_WORD = MOUTH_WORD + 3;
const ANIMATOR_FRAME_WORDS = LEVEL_WORD + 1;
const ANIMATOR_PAIR_WORDS = ANIMATOR_FRAME_WORDS * 2;
const PAIR_START = 1;
const FRAME_WORDS = 12;

export const WORKLET_LAYOUT = Object.freeze({
  VALUES_WORD,
  MOUTH_WORD,
  ANIMATOR_FRAME_WORDS,
  ANIMATOR_PAIR_WORDS,
  PAIR_START,
  FRAME_WORDS,
  CAPACITY: 4096,
  BATCH_CAPACITY: Math.ceil(4096 / 80) + 1,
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

export function validateSampleRate(rate) {
  if (!Number.isInteger(rate) || rate < 8_000 || rate > 192_000) {
    throw new RangeError(`Pyoko supports 8,000–192,000 Hz audio (got ${rate})`);
  }
}

export function resolveInputGain(inputGain = 1) {
  if (!Number.isFinite(inputGain) || inputGain < 0 || inputGain > 16) {
    throw new RangeError("Pyoko inputGain must be between 0 and 16");
  }
  return inputGain;
}

export function resolveMouthSmoothing(seconds = 0) {
  if (!Number.isFinite(seconds) || seconds < 0 || seconds > 1) {
    throw new RangeError("Pyoko mouthSmoothing must be between 0 and 1 seconds");
  }
  return seconds;
}

export function encodeEmotion({ warmth = 0, tension = 0, surprise = 0 } = {}) {
  return { warmth: clampUnit(warmth), tension: clampUnit(tension), surprise: clampUnit(surprise) };
}

export function resolveTick(tick) {
  if (tick === undefined) return 0;
  if (!Number.isSafeInteger(tick) || tick < 1) {
    throw new RangeError("Pyoko control tick must be a positive safe integer");
  }
  return tick;
}

export function resolvePartialTick(partialTick = "keep") {
  return resolveEnum(partialTick, PartialTick, "partialTick");
}

export function controlError(status) {
  switch (status) {
    case -2:
      return Object.assign(new RangeError("The Pyoko control tick has already been emitted"), {
        code: "late",
      });
    case -3:
      return Object.assign(new Error("The Pyoko animation control queue is full"), {
        code: "queue-full",
      });
    default:
      return Object.assign(new Error("Invalid Pyoko animation control"), { code: "invalid" });
  }
}

export function createAnimatorFrame() {
  return {
    tick: 0,
    seconds: 0,
    level: 0,
    weights: Object.fromEntries(Parameters.map((name) => [name, 0])),
    mouth: "closed",
    eyesClosed: false,
    dialogue: "listening",
  };
}

export function createFrame() {
  return {
    tick: 0,
    seconds: 0,
    vowels: [0, 0, 0, 0, 0],
    voice: 0,
    closure: 0,
    accent: 0,
    breath: 0,
    level: 0,
  };
}

export function writeFrameWordSlice(words, floats, offset, frame) {
  frame.tick = decodeTick(words, offset);
  frame.seconds = frame.tick / 100;
  for (let i = 0; i < 5; i++) frame.vowels[i] = floats[offset + 2 + i];
  frame.voice = floats[offset + 7];
  frame.closure = floats[offset + 8];
  frame.accent = floats[offset + 9];
  frame.breath = floats[offset + 10];
  frame.level = floats[offset + 11];
  return frame;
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

export function writeAnimatorWordSlice(words, floats, offset, frame) {
  for (let i = 0; i < Parameters.length; i++) {
    frame.weights[Parameters[i]] = floats[offset + VALUES_WORD + i];
  }
  writeState(words, offset, frame);
  frame.seconds = frame.tick / 100;
  frame.level = floats[offset + LEVEL_WORD];
  return frame;
}

function pairFraction(first, last, seconds) {
  if (last <= first || seconds >= last / 100) return 1;
  if (seconds <= first / 100) return 0;
  return (seconds * 100 - first) / (last - first);
}

function mixWord(values, index, stride, fraction) {
  const previous = values[index];
  return previous + (values[stride + index] - previous) * fraction;
}

export function writeFramePair(pair, values, seconds, frame) {
  const first = decodeTick(pair, 0);
  const last = decodeTick(pair, FRAME_WORDS);
  const mix = pairFraction(first, last, seconds);
  if (mix === 0 || mix === 1) {
    return writeFrameWordSlice(pair, values, mix * FRAME_WORDS, frame);
  }
  frame.tick = first;
  frame.seconds = seconds;
  for (let i = 0; i < 5; i++) frame.vowels[i] = mixWord(values, 2 + i, FRAME_WORDS, mix);
  frame.voice = mixWord(values, 7, FRAME_WORDS, mix);
  frame.closure = mixWord(values, 8, FRAME_WORDS, mix);
  frame.accent = mixWord(values, 9, FRAME_WORDS, mix);
  frame.breath = mixWord(values, 10, FRAME_WORDS, mix);
  frame.level = mixWord(values, 11, FRAME_WORDS, mix);
  return frame;
}

export function writeAnimatorPair(pair, valuesView, seconds, frame) {
  const first = decodeTick(pair, 0);
  const last = decodeTick(pair, ANIMATOR_FRAME_WORDS);
  const mix = pairFraction(first, last, seconds);
  if (mix === 0 || mix === 1) {
    return writeAnimatorWordSlice(pair, valuesView, mix * ANIMATOR_FRAME_WORDS, frame);
  }
  for (let i = 0; i < Parameters.length; i++) {
    frame.weights[Parameters[i]] = mixWord(valuesView, VALUES_WORD + i, ANIMATOR_FRAME_WORDS, mix);
  }
  writeState(pair, 0, frame);
  frame.seconds = seconds;
  frame.level = mixWord(valuesView, LEVEL_WORD, ANIMATOR_FRAME_WORDS, mix);
  return frame;
}
