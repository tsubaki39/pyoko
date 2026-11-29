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

export declare const Frontend: Readonly<{ micro: 0; dsp: 1 }>;
export declare const Persona: Readonly<{ balanced: 0; lively: 1; reserved: 2 }>;
export declare const DialogueEvent: Readonly<{
  automatic: 0;
  listen: 1;
  think: 2;
  speak: 3;
  interrupt: 4;
  partnerStarted: 5;
  partnerStopped: 6;
}>;
export declare const MouthNames: readonly [
  "closed",
  "neutralOpen",
  "a",
  "i",
  "u",
  "e",
  "o",
];
export declare const Mouth: Readonly<{
  closed: 0;
  neutralOpen: 1;
  a: 2;
  i: 3;
  u: 4;
  e: 5;
  o: 6;
}>;
export declare const DialogueNames: readonly [
  "listening",
  "thinking",
  "speaking",
  "recovering",
];
export declare const Dialogue: Readonly<{
  listening: 0;
  thinking: 1;
  speaking: 2;
  recovering: 3;
}>;
export declare const Tracks: Readonly<{ mouth: 1; face: 2; body: 4; all: 7 }>;

export type FrontendInput = "micro" | "dsp" | 0 | 1;
export type PersonaInput = "balanced" | "lively" | "reserved" | 0 | 1 | 2;
export type DialogueEventInput =
  | "automatic"
  | "listen"
  | "think"
  | "speak"
  | "interrupt"
  | "partnerStarted"
  | "partnerStopped"
  | 0
  | 1
  | 2
  | 3
  | 4
  | 5
  | 6;

export type TrackName = "mouth" | "face" | "body" | "all";
export type TrackMaskInput = number | TrackName | readonly TrackName[];
export type ProfileTarget = "live2d" | "vrm0" | "vrm" | "vrm1" | ProfileSpec;
export type WasmSource = string | URL | Response | BufferSource | WebAssembly.Module;

export interface ProfileTermSpec {
  source: (typeof Parameters)[number];
  scale: number;
}

export interface ProfileMappingSpec {
  id: string;
  track: "mouth" | "face" | "body";
  terms: ProfileTermSpec[];
  offset: number;
  min: number;
  max: number;
}

export interface ProfileCouplingSpec {
  target: string;
  driver: (typeof Parameters)[number];
  strength: number;
}

export interface ProfileSumLimitSpec {
  targets: string[];
  limit: number;
}

export interface ProfileSpec {
  mappings: ProfileMappingSpec[];
  couplings?: ProfileCouplingSpec[];
  sum_limits?: ProfileSumLimitSpec[];
}

export declare const LIVE2D_PROFILE: Readonly<ProfileSpec>;
export declare const VRM0_PROFILE: Readonly<ProfileSpec>;
export declare const VRM1_PROFILE: Readonly<ProfileSpec>;
export declare const VRM_PROFILE: Readonly<ProfileSpec>;

export interface EmotionInput {
  warmth?: number;
  tension?: number;
  surprise?: number;
}

export interface PyokoFrame {
  tick: number;
  readonly seconds: number;
  values: Float32Array;
  mouth: number;
  readonly mouthName: (typeof MouthNames)[number];
  eyesClosed: boolean;
  dialogue: number;
  readonly dialogueName: (typeof DialogueNames)[number];
}

export type FrameInput = Pick<PyokoFrame, "values"> | Float32Array;

export type ParameterVisitor = (id: string, value: number, index: number) => void;

export interface PyokoEventMap {
  mouthchange: CustomEvent<{
    tick: number;
    mouth: number;
    mouthName: (typeof MouthNames)[number];
  }>;
  dialoguechange: CustomEvent<{
    tick: number;
    dialogue: number;
    dialogueName: (typeof DialogueNames)[number];
  }>;
  blink: CustomEvent<{
    tick: number;
    eyesClosed: boolean;
  }>;
}

export declare class ProfileRetargeter {
  constructor(spec?: ProfileTarget);
  readonly ids: readonly string[];
  readonly count: number;
  readonly disposed: boolean;
  apply(frameOrValues: FrameInput, tracks?: TrackMaskInput, out?: Float32Array): Float32Array;
  applyEach(
    frameOrValues: FrameInput,
    visitor: ParameterVisitor,
    tracks?: TrackMaskInput,
  ): void;
  toObject<T extends Record<string, number> = Record<string, number>>(
    frameOrValues: FrameInput,
    tracks?: TrackMaskInput,
    target?: T,
  ): T;
  dispose(): void;
  [Symbol.dispose](): void;
}

export interface CreatePyokoOptions {
  wasm?: WasmSource;
  workletUrl?: string | URL;
  frontend?: FrontendInput;
  persona?: PersonaInput;
  weights?: BufferSource | string | URL;
  profile?: ProfileTarget;
  /** Pass input PCM directly to output channels. @default true */
  passthrough?: boolean;
}

export interface CreateOfflineAnalyzerOptions {
  wasm?: WasmSource;
  sampleRate?: number;
  frontend?: FrontendInput;
  persona?: PersonaInput;
  weights?: BufferSource | string | URL;
}

export declare class PyokoEngine extends EventTarget {
  private constructor();
  readonly node: AudioWorkletNode;
  readonly transport: "sab" | "port";
  readonly profile: ProfileRetargeter | null;
  readonly disposed: boolean;
  on<K extends keyof PyokoEventMap>(
    type: K,
    listener: (event: PyokoEventMap[K]) => void,
    options?: boolean | AddEventListenerOptions,
  ): () => void;
  addEventListener<K extends keyof PyokoEventMap>(
    type: K,
    listener: ((this: PyokoEngine, ev: PyokoEventMap[K]) => unknown) | EventListenerObject | null,
    options?: boolean | AddEventListenerOptions,
  ): void;
  addEventListener(
    type: string,
    listener: EventListenerOrEventListenerObject | null,
    options?: boolean | AddEventListenerOptions,
  ): void;
  createProfile(spec?: ProfileTarget): ProfileRetargeter;
  useProfile(spec?: ProfileTarget): ProfileRetargeter;
  connect(input: AudioNode | MediaStream, destination?: AudioNode): this;
  event(event: DialogueEventInput): void;
  speak(): void;
  listen(): void;
  think(): void;
  interrupt(): void;
  automatic(): void;
  partner(speaking?: boolean): void;
  setEmotion(emotion?: EmotionInput): void;
  sample(audioRelativeSeconds?: number, outFrame?: PyokoFrame): PyokoFrame;
  snapshot(audioRelativeSeconds?: number): PyokoFrame;
  sampleProfile(
    tracks?: TrackMaskInput,
    audioRelativeSeconds?: number,
    out?: Float32Array,
  ): Float32Array;
  applyProfile(
    visitor: ParameterVisitor,
    tracks?: TrackMaskInput,
    audioRelativeSeconds?: number,
  ): void;
  dispose(): Promise<void>;
  [Symbol.asyncDispose](): Promise<void>;
}

export declare class OfflineAnalyzer {
  private constructor();
  readonly sampleRate: number;
  readonly disposed: boolean;
  event(event: DialogueEventInput): void;
  speak(): void;
  listen(): void;
  think(): void;
  interrupt(): void;
  automatic(): void;
  partner(speaking?: boolean): void;
  setEmotion(emotion?: EmotionInput): void;
  push(pcm: Float32Array, emit?: (frame: PyokoFrame) => void): PyokoFrame[];
  flush(emit?: (frame: PyokoFrame) => void): PyokoFrame[];
  analyze(pcmOrAudioBuffer: Float32Array | AudioBuffer): PyokoFrame[];
  dispose(): void;
  [Symbol.dispose](): void;
}

export function loadPyokoWasm(source?: WasmSource): Promise<WebAssembly.Module>;
export function createRetargeter(spec?: ProfileTarget): ProfileRetargeter;
export function createPyoko(
  context: BaseAudioContext,
  options?: CreatePyokoOptions,
): Promise<PyokoEngine>;
export function createOfflineAnalyzer(
  options?: CreateOfflineAnalyzerOptions,
): Promise<OfflineAnalyzer>;
