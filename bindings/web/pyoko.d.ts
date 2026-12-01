/// <reference lib="esnext.disposable" />

import type {
  Animator,
  AnimatorOptions,
  Character,
  CharacterControls,
  ControlErrorCode,
  DialogueState,
  FlushOptions,
  Frame,
  LipSync,
  LipSyncFrame,
  LipSyncOptions as CoreLipSyncOptions,
  MouthShape,
  ResetOptions,
  Tuning,
} from "./core.mjs";

export {
  createFrame,
  createLipSyncFrame,
  LIVE2D_PROFILE,
  Parameters,
  Profile,
  VRM0_PROFILE,
  VRM1_PROFILE,
} from "./core.mjs";
export type {
  Animator,
  AnimatorOptions,
  Character,
  CharacterControls,
  ControlError,
  ControlErrorCode,
  DialogueMode,
  DialogueState,
  Emotion,
  FlushOptions,
  Frame,
  LipSync,
  LipSyncFrame,
  LipSyncValues,
  MouthShape,
  ParameterName,
  PartialTick,
  Persona,
  ProfileOptions,
  ProfileSpec,
  ResetOptions,
  Track,
  Tuning,
} from "./core.mjs";

export type WasmSource = string | URL | Response | BufferSource | WebAssembly.Module;

interface AudioOptions extends Pick<CoreLipSyncOptions, "frontend"> {
  wasm?: WasmSource;
  weights?: BufferSource | string | URL;
}

interface CharacterAudioOptions extends AudioOptions, AnimatorOptions {
  tuning?: Tuning;
}

export interface LipSyncOptions extends AudioOptions {
  sampleRate: number;
}

export interface CharacterOptions extends CharacterAudioOptions {
  sampleRate: number;
}

export interface LipSyncWorkletOptions extends AudioOptions {
  workletUrl?: string | URL;
}

export interface CharacterWorkletOptions extends CharacterAudioOptions {
  workletUrl?: string | URL;
}

interface WorkletAnalysis<T> extends EventTarget, AsyncDisposable {
  readonly node: AudioWorkletNode;
  readonly disposed: boolean;
  readonly lookaheadTicks: number;
  attach(source: AudioNode | MediaStream): () => void;
  /** Read the latest snapshot. A port-only worklet refreshes it asynchronously. */
  read(into?: T): T;
  /** Interpolate the latest pair at caller-selected, stream-relative seconds. */
  sample(seconds: number, into?: T): T;
  flush(options?: FlushOptions): Promise<void>;
  reset(options?: ResetOptions): Promise<void>;
  dispose(): Promise<void>;
}

export interface CharacterWorkletEvents {
  mouthchange: CustomEvent<{ tick: number; mouth: MouthShape }>;
  dialoguechange: CustomEvent<{ tick: number; dialogue: DialogueState }>;
  blink: CustomEvent<{ tick: number; eyesClosed: boolean }>;
  controlerror: CustomEvent<{ tick?: number; code: ControlErrorCode; message: string }>;
  processorerror: Event;
}

export type LipSyncWorklet = WorkletAnalysis<LipSyncFrame>;

export interface CharacterWorklet extends WorkletAnalysis<Frame>, CharacterControls {
  addEventListener<K extends keyof CharacterWorkletEvents>(
    type: K,
    listener:
      | ((this: CharacterWorklet, event: CharacterWorkletEvents[K]) => unknown)
      | EventListenerObject
      | null,
    options?: boolean | AddEventListenerOptions,
  ): void;
  addEventListener(
    type: string,
    listener: EventListenerOrEventListenerObject | null,
    options?: boolean | AddEventListenerOptions,
  ): void;
  removeEventListener<K extends keyof CharacterWorkletEvents>(
    type: K,
    listener:
      | ((this: CharacterWorklet, event: CharacterWorkletEvents[K]) => unknown)
      | EventListenerObject
      | null,
    options?: boolean | EventListenerOptions,
  ): void;
  removeEventListener(
    type: string,
    listener: EventListenerOrEventListenerObject | null,
    options?: boolean | EventListenerOptions,
  ): void;
}

export function loadWasm(source?: WasmSource): Promise<WebAssembly.Module>;
export function createLipSync(options: LipSyncOptions): Promise<LipSync>;
export function createCharacter(options: CharacterOptions): Promise<Character>;
export function createAnimator(
  options?: AnimatorOptions & { wasm?: WasmSource },
): Promise<Animator>;
export function createLipSyncWorklet(
  context: AudioContext,
  options?: LipSyncWorkletOptions,
): Promise<LipSyncWorklet>;
export function createCharacterWorklet(
  context: AudioContext,
  options?: CharacterWorkletOptions,
): Promise<CharacterWorklet>;
export function analyzeLipSync(
  audio: AudioBuffer,
  options?: AudioOptions & FlushOptions,
): Promise<LipSyncFrame[]>;
export function analyzeCharacter(
  audio: AudioBuffer,
  options?: CharacterAudioOptions & FlushOptions,
): Promise<Frame[]>;
