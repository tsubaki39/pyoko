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
export type WasmSource = string | URL | Response | BufferSource | WebAssembly.Module;

export interface Frame {
  /** Tick of the discrete state, at 100 Hz. */
  tick: number;
  /** Continuous sample time in seconds since analysis started. May fall between discrete ticks. */
  seconds: number;
  /** Normalized RMS level of the analysis input, including inputGain. */
  volume: number;
  /** Named animation weights. The two head axes are signed. */
  weights: Record<ParameterName, number>;
  mouth: MouthShape;
  eyesClosed: boolean;
  dialogue: DialogueState;
}

/** Allocate a caller-owned frame for reuse with read or sample. */
export function createFrame(): Frame;

export interface Tuning {
  /** Linear gain applied to analysis input. Range 0–16. Defaults to 1. */
  inputGain?: number;
  /** Additional smoothing time constant for continuous mouth weights, in seconds. Range 0–1. Defaults to 0. */
  mouthSmoothing?: number;
}

export interface Emotion {
  warmth?: number;
  tension?: number;
  surprise?: number;
}

export interface AnalysisOptions {
  frontend?: "micro" | "dsp";
  persona?: "balanced" | "lively" | "reserved";
  tuning?: Tuning;
  wasm?: WasmSource;
  /** External PYKO model for the micro frontend. */
  weights?: BufferSource | string | URL;
}

export interface LipSyncOptions extends AnalysisOptions {
  workletUrl?: string | URL;
}

export interface PcmOptions extends AnalysisOptions {
  /** Sample rate of supplied PCM, from 8,000 to 192,000 Hz. */
  sampleRate: number;
}

export interface FinishOptions {
  /** Pad the final partial audio tick with silence. Defaults to "pad". */
  partialTick?: "pad" | "discard";
}

export type ControlErrorCode = "invalid" | "late" | "queue-full" | "finished";

/** A synchronous failure to schedule a PCM control. */
export interface ControlError extends Error {
  readonly code: ControlErrorCode;
}

export interface LipSyncEvents {
  mouthchange: CustomEvent<{ tick: number; mouth: MouthShape }>;
  dialoguechange: CustomEvent<{ tick: number; dialogue: DialogueState }>;
  blink: CustomEvent<{ tick: number; eyesClosed: boolean }>;
  /** Asynchronous scheduling failure. Use code to handle it and message for diagnostics. */
  controlerror: CustomEvent<{ tick?: number; code: ControlErrorCode; message: string }>;
  processorerror: Event;
}

interface PerformanceControls {
  /** The optional 100 Hz audio tick must not have been emitted. The default is the next input tick. */
  setDialogue(mode: DialogueMode, tick?: number): void;
  setPartnerSpeaking(speaking: boolean, tick?: number): void;
  setEmotion(emotion?: Emotion, tick?: number): void;
  /** Update only the supplied tuning fields. */
  configure(tuning: Tuning): void;
}

export interface LipSync extends EventTarget, PerformanceControls, AsyncDisposable {
  readonly disposed: boolean;
  readonly finished: boolean;
  /** Attach silent analysis. The returned function detaches this input. */
  attach(source: AudioNode | MediaStream): () => void;
  /** Read one tick plus model lookahead behind the audio clock. Reuses the supplied frame. */
  read(frame?: Frame): Frame;
  /** Interpolate weights and volume at analysis-relative seconds, clamped to the last two ticks. */
  sample(seconds: number, frame?: Frame): Frame;
  /** End analysis and keep the final frame available. */
  finish(options?: FinishOptions): Promise<void>;
  dispose(): Promise<void>;
  addEventListener<K extends keyof LipSyncEvents>(
    type: K,
    listener: ((this: LipSync, event: LipSyncEvents[K]) => unknown) | EventListenerObject | null,
    options?: boolean | AddEventListenerOptions,
  ): void;
  addEventListener(
    type: string,
    listener: EventListenerOrEventListenerObject | null,
    options?: boolean | AddEventListenerOptions,
  ): void;
  removeEventListener<K extends keyof LipSyncEvents>(
    type: K,
    listener: ((this: LipSync, event: LipSyncEvents[K]) => unknown) | EventListenerObject | null,
    options?: boolean | EventListenerOptions,
  ): void;
  removeEventListener(
    type: string,
    listener: EventListenerOrEventListenerObject | null,
    options?: boolean | EventListenerOptions,
  ): void;
}

/** Control scheduling failures throw a ControlError synchronously. */
export interface PcmAnalyzer extends PerformanceControls, Disposable {
  readonly sampleRate: number;
  readonly disposed: boolean;
  readonly finished: boolean;
  push(pcm: Float32Array): Frame[];
  /** Drain pending frames and end the stream. */
  finish(options?: FinishOptions): Frame[];
  dispose(): void;
}

export function loadWasm(source?: WasmSource): Promise<WebAssembly.Module>;
export function createLipSync(context: AudioContext, options?: LipSyncOptions): Promise<LipSync>;
export function createPcmAnalyzer(options: PcmOptions): Promise<PcmAnalyzer>;
export function analyzeAudio(
  audio: AudioBuffer,
  options?: AnalysisOptions & FinishOptions,
): Promise<Frame[]>;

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
  apply(frame: Pick<Frame, "weights">, write: (id: string, value: number) => void): void;
  map(frame: Pick<Frame, "weights">, into?: Record<string, number>): Record<string, number>;
}
