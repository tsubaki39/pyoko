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

export interface Frame extends LipSyncValues {
  tick: number;
  seconds: number;
  vowels: [number, number, number, number, number];
}

export interface AnimatorFrame {
  tick: number;
  seconds: number;
  level: number;
  weights: Record<ParameterName, number>;
  mouth: MouthShape;
  eyesClosed: boolean;
  dialogue: DialogueState;
}

export function createFrame(): Frame;
export function createAnimatorFrame(): AnimatorFrame;

export interface InputTuning {
  inputGain?: number | undefined;
}

export interface AnimatorTuning {
  mouthSmoothing?: number | undefined;
}

export interface Emotion {
  warmth?: number;
  tension?: number;
  surprise?: number;
}

export interface LipSyncOptions extends InputTuning {
  sampleRate: number;
  frontend?: "micro" | "dsp";
  weights?: BufferSource;
}

export interface AnimatorOptions extends AnimatorTuning {
  persona?: Persona;
}

export type FlushMode = "pad" | "keep" | "discard";

export interface FlushOptions {
  /** Defaults to "pad", which pads an incomplete final tick with silence. */
  flushMode?: FlushMode;
}

export interface ResetOptions {
  /** Keep the adaptive CMVN statistics while restarting the clock at zero. */
  preserveCmvn?: boolean;
}

export type ControlErrorCode = "invalid" | "late" | "queue-full";
export interface ControlError extends Error {
  readonly code: ControlErrorCode;
}

export interface LipSync extends Disposable {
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
  flushPcm(flushMode?: FlushMode): number;
  readFrame(index: number, into?: Frame): Frame;
  read(into?: Frame): Frame;
  sample(seconds: number, into?: Frame): Frame;
  configure(tuning?: InputTuning): void;
  push(pcm: Float32Array): Frame[];
  flush(options?: FlushOptions): Frame[];
  reset(options?: ResetOptions): void;
  dispose(): void;
}

export interface Animator extends Disposable {
  readonly disposed: boolean;
  /** Advance to the incoming tick. Unstamped inputs advance one tick.
   * For skipped ticks, hold the last input for up to one second. Reset when
   * the source restarts its clock. Zero, repeated and older ticks leave state unchanged.
   */
  step(lipSync: LipSyncValues, into?: AnimatorFrame): AnimatorFrame;
  read(into?: AnimatorFrame): AnimatorFrame;
  sample(seconds: number, into?: AnimatorFrame): AnimatorFrame;
  setDialogue(mode: DialogueMode, tick?: number): void;
  setPartnerSpeaking(speaking: boolean, tick?: number): void;
  setEmotion(emotion?: Emotion, tick?: number): void;
  configure(tuning?: AnimatorTuning): void;
  reset(): void;
  dispose(): void;
}

export function createLipSync(
  wasm: CompiledWasm,
  options: LipSyncOptions,
): LipSync;
export function createAnimator(wasm: CompiledWasm, options?: AnimatorOptions): Animator;
export function analyzeAudio(
  wasm: CompiledWasm,
  pcm: Float32Array,
  options: LipSyncOptions & FlushOptions,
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
  /** Writes values for mouth destinations. */
  apply(frame: LipSyncValues, write: (id: string, value: number) => void): void;
  /** Writes values for the selected animation tracks. */
  applyAnimator(
    frame: Pick<AnimatorFrame, "weights">,
    write: (id: string, value: number) => void,
  ): void;
  map(
    frame: Pick<AnimatorFrame, "weights"> | LipSyncValues,
    into?: Record<string, number>,
  ): Record<string, number>;
}
