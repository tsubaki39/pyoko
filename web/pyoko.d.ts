export interface Frame {
  /** End of a 10 ms source interval. The worklet restarts at 1 after idle (tick 0). */
  readonly tick: number;
  /** VRM aa, ih, ou, ee, oh or Live2D ParamA/I/U/E/O. Includes speech and lip closure. */
  readonly vowels: readonly [a: number, i: number, u: number, e: number, o: number];
  /** Live2D ParamMouthOpenY from 0 to 1. */
  readonly open: number;
  /** Live2D ParamMouthForm from -1 (rounded) to 1 (spread). */
  readonly form: number;
  readonly closure: number;
  readonly speech: number;
}

export interface Stream {
  readonly sampleRate: number;
  readonly latest: Frame;
  push(samples: Float32Array): Frame[];
  /** Finish an utterance and drain pending poses while keeping the clock. */
  flush(): Frame[];
  /** Discard buffered audio and restart at tick 0. */
  reset(): void;
  dispose(): void;
}

export interface Model {
  /** Future audio in 10 ms ticks. */
  readonly lookahead: number;
  stream(sampleRate: number): Stream;
  dispose(): void;
}

type Source = BufferSource | Response | string | URL;

// Workers can use loadModel() without including the DOM library.
type WebAudioType<Name extends string> = typeof globalThis extends Record<Name, { prototype: infer T }>
  ? T
  : never;

export interface ModelOptions {
  wasm?: Source | WebAssembly.Module;
  /** Optionally replace the TonePrism GGUF built into pyoko.wasm. */
  weights?: Source;
}

export interface LipSyncOptions extends ModelOptions {
  workletUrl?: string | URL;
  /** Includes the idle pose at tick 0 after a reset or the end of a release. */
  onFrame?: (frame: Frame) => void;
}

export interface LipSync {
  /** One input and one pass-through output. Connect to a destination only for playback. */
  readonly node: WebAudioType<"AudioWorkletNode">;
  /** Future audio in 10 ms ticks. */
  readonly lookahead: number;
  readonly latest: Frame;
  /**
   * Return to tick 0 immediately and clear pending analysis in the worklet.
   * Disconnect the previous source, then await reset() before starting the next one.
   */
  reset(): Promise<void>;
  dispose(): void;
}

export function loadModel(options?: ModelOptions): Promise<Model>;

export function createLipSync(
  context: WebAudioType<"BaseAudioContext">,
  options?: LipSyncOptions,
): Promise<LipSync>;
