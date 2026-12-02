/// <reference lib="esnext.disposable" />

import type {
  Animator,
  AnimatorOptions,
  FlushOptions,
  Frame,
  InputTuning,
  LipSyncOptions as CoreLipSyncOptions,
  ResetOptions,
} from "./core.mjs";

export {
  createAnimatorFrame,
  createFrame,
  LIVE2D_PROFILE,
  Parameters,
  Profile,
  VRM0_PROFILE,
  VRM1_PROFILE,
} from "./core.mjs";
export type {
  Animator,
  AnimatorFrame,
  AnimatorOptions,
  AnimatorTuning,
  ControlError,
  ControlErrorCode,
  DialogueMode,
  DialogueState,
  Emotion,
  FlushMode,
  FlushOptions,
  Frame,
  InputTuning,
  LipSyncValues,
  MouthShape,
  ParameterName,
  Persona,
  ProfileOptions,
  ProfileSpec,
  ResetOptions,
  Track,
} from "./core.mjs";

export type WasmSource = string | URL | Response | BufferSource | WebAssembly.Module;

export interface AudioOptions extends Pick<CoreLipSyncOptions, "frontend">, InputTuning {
  wasm?: WasmSource;
  weights?: BufferSource | string | URL;
}

export interface LipSyncOptions extends AudioOptions {
  workletUrl?: string | URL;
}

export interface LipSync extends EventTarget, AsyncDisposable {
  readonly node: AudioWorkletNode;
  readonly sampleRate: number;
  readonly disposed: boolean;
  readonly lookaheadTicks: number;
  attach(source: AudioNode | MediaStream): () => void;
  /** Read the latest snapshot. A port-only worklet refreshes it asynchronously. */
  read(into?: Frame): Frame;
  /** Interpolate the latest pair at caller-selected, stream-relative seconds. */
  sample(seconds: number, into?: Frame): Frame;
  configure(tuning?: InputTuning): Promise<void>;
  flush(options?: FlushOptions): Promise<void>;
  reset(options?: ResetOptions): Promise<void>;
  dispose(): Promise<void>;
}

export function loadWasm(source?: WasmSource): Promise<WebAssembly.Module>;
export function createLipSync(
  context: AudioContext,
  options?: LipSyncOptions,
): Promise<LipSync>;
export function createAnimator(
  options?: AnimatorOptions & { wasm?: WasmSource },
): Promise<Animator>;
/** Analyze an AudioBuffer at its own sample rate. Defaults to padding the final tick. */
export function analyzeAudio(
  audio: AudioBuffer,
  options?: AudioOptions & FlushOptions,
): Promise<Frame[]>;
