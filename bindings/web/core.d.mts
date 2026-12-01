/// <reference lib="esnext.disposable" />

export declare const Parameters: readonly [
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
];

export type ParameterName = (typeof Parameters)[number];
export type MouthShape = "closed" | "neutralOpen" | "a" | "i" | "u" | "e" | "o";
export type DialogueState = "listening" | "thinking" | "speaking" | "recovering";
export type DialogueMode = "automatic" | "listen" | "think" | "speak" | "interrupt";
export type Persona = "balanced" | "lively" | "reserved";
export type CompiledWasm = WebAssembly.Module | WebAssembly.Instance;

export interface LipSyncValues {
  tick?: number;
  /** A, I, U, E and O, in that order. */
  vowels: readonly [number, number, number, number, number] | Float32Array;
  voice: number;
  closure: number;
  accent: number;
  breath: number;
  level: number;
}

export interface LipSyncFrame extends LipSyncValues {
  tick: number;
  seconds: number;
  vowels: [number, number, number, number, number];
}

export interface Frame {
  tick: number;
  seconds: number;
  volume: number;
  weights: Record<ParameterName, number>;
  mouth: MouthShape;
  eyesClosed: boolean;
  dialogue: DialogueState;
}

export function createLipSyncFrame(): LipSyncFrame;
export function createFrame(): Frame;

export interface Tuning {
  inputGain?: number;
  mouthSmoothing?: number;
}

export interface Emotion {
  warmth?: number;
  tension?: number;
  surprise?: number;
}

export interface LipSyncOptions {
  sampleRate: number;
  frontend?: "micro" | "dsp";
  weights?: BufferSource;
}

export interface CharacterOptions extends LipSyncOptions, AnimatorOptions {
  tuning?: Tuning;
}

export interface AnimatorOptions {
  persona?: Persona;
}

export type PartialTick = "keep" | "pad" | "discard";

export interface FlushOptions {
  /** Defaults to "keep", which retains partial PCM. */
  partialTick?: PartialTick;
}

export interface ResetOptions {
  /** Keep the adaptive CMVN statistics while restarting the clock at zero. */
  preserveCmvn?: boolean;
}

export type ControlErrorCode = "invalid" | "late" | "queue-full";
export interface ControlError extends Error {
  readonly code: ControlErrorCode;
}

export interface CharacterControls {
  setDialogue(mode: DialogueMode, tick?: number): void;
  setPartnerSpeaking(speaking: boolean, tick?: number): void;
  setEmotion(emotion?: Emotion, tick?: number): void;
  configure(tuning: Tuning): void;
}

export interface PcmStream<T> extends Disposable {
  readonly sampleRate: number;
  readonly lookaheadTicks: number;
  readonly disposed: boolean;
  /** Reusable mono PCM buffer. Fill the first count samples before pushPcm. */
  readonly pcm: Float32Array;
  /** Number of 32-bit words per packed frame. */
  readonly frameWords: number;
  /** Read-only views invalidated by WASM memory growth. Fetch the view again before reuse. */
  readonly pairWords: Int32Array;
  readonly batchWords: Int32Array;
  /** Returns the number of frames written to the start of the batch view. */
  pushPcm(count: number): number;
  flushPcm(partialTick?: PartialTick): number;
  readFrame(index: number, into?: T): T;
  read(into?: T): T;
  sample(seconds: number, into?: T): T;
  push(pcm: Float32Array): T[];
  flush(options?: FlushOptions): T[];
  reset(options?: ResetOptions): void;
  dispose(): void;
}

export type LipSync = PcmStream<LipSyncFrame>;

export interface Character extends PcmStream<Frame>, CharacterControls {}

export interface Animator extends Disposable {
  readonly disposed: boolean;
  step(lipSync: LipSyncValues, into?: Frame): Frame;
  sample(seconds: number, into?: Frame): Frame;
  setDialogue(mode: DialogueMode): void;
  setPartnerSpeaking(speaking: boolean): void;
  setEmotion(emotion?: Emotion): void;
  reset(): void;
  dispose(): void;
}

export function createLipSync(
  wasm: CompiledWasm,
  options: LipSyncOptions,
): LipSync;
export function createCharacter(wasm: CompiledWasm, options: CharacterOptions): Character;
export function createAnimator(wasm: CompiledWasm, options?: AnimatorOptions): Animator;
export function analyzeLipSync(
  wasm: CompiledWasm,
  pcm: Float32Array,
  options: LipSyncOptions & FlushOptions,
): LipSyncFrame[];
export function analyzeCharacter(
  wasm: CompiledWasm,
  pcm: Float32Array,
  options: CharacterOptions & FlushOptions,
): Frame[];

export type Track = "mouth" | "face" | "body";

export interface ProfileSpec {
  readonly mappings: readonly {
    readonly id: string;
    readonly track: Track;
    readonly terms: readonly { readonly source: ParameterName; readonly scale: number }[];
    readonly offset: number;
    readonly min: number;
    readonly max: number;
  }[];
  readonly couplings?: readonly {
    readonly target: string;
    readonly driver: ParameterName;
    readonly strength: number;
  }[];
  readonly sum_limits?: readonly { readonly targets: readonly string[]; readonly limit: number }[];
}

export declare const LIVE2D_PROFILE: ProfileSpec;
export declare const VRM0_PROFILE: ProfileSpec;
export declare const VRM1_PROFILE: ProfileSpec;

export interface ProfileOptions {
  tracks?: "all" | Track | readonly Track[];
}

export declare class Profile {
  private constructor();
  static prepare(spec: ProfileSpec, options?: ProfileOptions): Profile;
  static fromJson(json: string, options?: ProfileOptions): Profile;
  static live2d(options?: ProfileOptions): Profile;
  static vrm0(options?: ProfileOptions): Profile;
  static vrm1(options?: ProfileOptions): Profile;
  /** Destination IDs belonging to the selected tracks, in profile order. */
  readonly ids: readonly string[];
  apply(
    frame: Pick<Frame, "weights"> | LipSyncValues,
    write: (id: string, value: number) => void,
  ): void;
  map(
    frame: Pick<Frame, "weights"> | LipSyncValues,
    into?: Record<string, number>,
  ): Record<string, number>;
}
