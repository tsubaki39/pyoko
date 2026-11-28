# pyoko

面向普通话、日语与英语角色表演的纯 Rust 引擎。输入单声道人声 PCM，输出五元音口型、闭唇、呼吸、眉眼、头部动作，以及可用于立绘差分的离散状态。默认构建使用纯 Rust 依赖，在 CPU 上运行，权重随程序嵌入。

## 实时运行

```rust
use pyoko::{DialogueEvent, Engine, Frame, Parameter, SampleRateError};

fn on_pcm(engine: &mut Engine, pcm: &[f32]) -> Frame {
    engine.push(pcm, |frame| {
        // 把帧写入预分配队列，或在这里读取各语义通道。
        let _jaw = frame.get(Parameter::JawOpen);
    });
    let pair = engine.frames();
    pair.sample(pair.current.seconds() - 0.005)
}

fn main() -> Result<(), SampleRateError> {
    let mut engine = Engine::new(48_000)?;
    engine.performance_mut().event(DialogueEvent::Speak);
    let _frame = on_pcm(&mut engine, &[0.0; 480]);
    Ok(())
}
```

- `push` 接收任意分块的 `f32` 单声道 PCM，范围为 −1 到 1，支持 8–192 kHz。音频回调可预先创建引擎，并在回调内驱动引擎及预分配的输出缓冲区。流结束时可调用 `flush` 排出最后 `30 ms` 前瞻缓冲帧。
- 分析器使用 25 ms 的尾随窗（1024 点零填充 FFT），每 10 ms 产生一帧。默认 `Micro` 内部计算 32 维均值中心化对数梅尔谱（60–7600 Hz）与语音门控因果 EMA-CMVN、16 维声道倒谱 DCT 包络、16 维因果倒谱速度差分（`0.5 * (c[t] - c[t-2])`）和 6 维动力学特征（共 70 维），输入 5 层 192 通道扩张因果 SwiGLU-TCN + LayerNorm（`[d=1,2,4,8,16]`，`k=3`，`630 ms` 感受野 + `30 ms` 声学前瞻，`PYKO` v1 分组 `int8` 量化存储，约 `1,173 KB`）。使用 `Engine::with_frontend(rate, Dsp, persona)` 可切换到零权重、零前瞻的共振峰与瞬态估计。自定义实现可以接入 `Frontend`。
- `Frame.tick` 从 PCM 起点计时，每秒 100 tick。把包围音频播放时间的两帧交给渲染线程，通过 `FramePair::sample` 获取任意渲染频率的连续插值。实时展示可将渲染采样时间设为音频处理时钟减去一个 tick。离散口型、闭眼和对话状态在记录的 tick 切换。
- 默认根据语音活动进入和退出说话状态。对话系统也可显式发送 `Listen`、`Think`、`Speak` 或 `Interrupt`。伙伴说话时发送 `PartnerStarted`，停止后发送 `PartnerStopped`。打断会回收口型并进入聆听，下一次 `Speak` 可接管，也可发送 `Automatic` 恢复语音驱动。PCM 输入应为角色自己的话音，伙伴状态由事件传递。需要推进静音期间的动作时，继续送入静音 PCM。
- `Persona` 提供 `Balanced`、`Lively`、`Reserved` 三种阻尼设定。`Emotion` 提供温和、紧张和惊讶三个连续基线。

### 重定向

`Profile::live2d()` 给出 Cubism 参数名，`Profile::vrm()` 给出 VRM 表情名和角度制的 `head.pitch`、`head.yaw`。实时宿主按 `mappings()` 的顺序分配结果缓冲区，再用 `Profile::apply` 应用到角色模型。启用 `profiles` feature 可用 `Profile::from_json` 载入角色配置。宿主继续负责把参数写入使用的 Live2D 或 VRM 渲染器。

每个映射先对 Canonical 参数加权求和，再执行偏移和钳位。耦合规则按源参数压低目标上限，例如闭唇时收窄下颌。和限制可约束相互叠加的表情，例如让 VRM 元音权重之和不超过 1。轨道掩码可独立控制 `mouth`、`face` 和 `body`，被掩码关闭的输出槽保持原值。

### 绑定

| 宿主      | 入口                                                                                                                                                                                                                                                |
| --------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Rust      | `pyoko::Engine`、`Performance`、`Profile`                                                                                                                                                                                                           |
| Bevy 0.20 | `bevy_pyoko::connect(engine, capacity)` 返回音频线程的 `AudioInput` 与 ECS 资源 `PerformanceFrames`。插入资源并添加 `PyokoPlugin`，在 `PreUpdate` 后读取。队列满时 `push` 返回丢弃数。                                                              |
| C ABI     | `cargo build -p pyoko-c --release`，包含 [pyoko.h](bindings/c/pyoko.h)。调用者管理句柄生命周期和跨线程传输。支持每 tick 回调、`pyoko_flush` 尾部刷新、帧插值、自定义 `PYKO` 权重加载与 JSON Profile。                                               |
| WASM      | 运行 `just setup && just build-wasm`（可选 `just build-wasm-slim` 构建无内置权重瘦身版，或附加 `RUSTFLAGS="-C target-feature=+simd128"` / `wasm-opt -Oz`），将 [bindings/web](bindings/web)（含同目录生成的 `pyoko.wasm`）直接作为 `pyoko` 包部署。 |

C ABI 声明修改后，从仓库根目录重新生成头文件（`just cbindgen`）。加上 `--verify` 可检查仓库中的版本（已包含在 `just check` 中）。

```sh
cargo install cbindgen
cbindgen --config bindings/c/cbindgen.toml --crate pyoko-c --output bindings/c/pyoko.h
```

浏览器页面推荐启用安全上下文和跨源隔离响应头（`Cross-Origin-Opener-Policy: same-origin`、`Cross-Origin-Embedder-Policy: require-corp`）以开启无锁 `SharedArrayBuffer` 零拷贝传输；未启用跨源隔离时会自动降级为按帧 `MessagePort` 快照传递。独立音频线程仅实例化唯一一份不含 `serde_json` 的 `pyoko.wasm`，角色重定向在主线程纯 JS 运行，并额外提供面向 TTS / `AudioBuffer` 批处理的 `createOfflineAnalyzer`。可通过前端包名 `pyoko`（位于 [bindings/web](bindings/web)）接入，`passthrough` 默认为 `true`（仅做采集分析不回放时传 `passthrough: false`）：

```js
import { createPyoko } from "pyoko";

const pyoko = await createPyoko(context, { profile: "live2d" });
pyoko.connect(sourceOrMediaStream, context.destination);
pyoko.on("mouthchange", ({ detail }) => updateSprite(detail.mouthName));

function render() {
  pyoko.applyProfile((id, value) => setParameter(id, value));
  requestAnimationFrame(render);
}
requestAnimationFrame(render);
```

## 离线编译

```sh
cargo build --release --features offline --bin pyoko
target/release/pyoko compile voice.wav take.motion3.json
target/release/pyoko compile voice.wav take.vrma --tracks mouth,face,body
target/release/pyoko compile voice.wav take.json --alignment timed.json
target/release/pyoko profile live2d
target/release/pyoko profile vrm
```

Windows 使用 `target/release/pyoko.exe`。输入为 PCM 或 IEEE float WAV，多声道会下混。默认前瞻 30 ms，尾部回收 180 ms。可用 `--lookahead-ticks 0 --tail-ticks 0` 获得无前瞻和无额外回收的时间轴。使用 `--profile profile.json` 覆盖角色映射，使用 `--tolerance` 控制抽稀误差。IR 保留离散状态、原始音频时长及对齐数据。Cubism 导出 v3 参数曲线，VRMA 导出 VRM Animation 1.0 表情和头部旋转。 [Cubism Motion](https://docs.live2d.com/en/cubism-sdk-manual/motion/) · [VRM Animation 1.0](https://github.com/vrm-c/vrm-specification/tree/master/specification/VRMC_vrm_animation-1.0)

对齐 JSON 的时间单位为秒，`cues` 按时间排序且互不重叠，`events` 按时间排序。可使用 `a`、`i`、`u`、`e`、`o`、`closed`、`breath`。`strength` 默认 1。单个日语元音假名或拉丁元音可在 `text` 中直接给出。

```json
{
  "transcript": "あ",
  "cues": [{ "start": 0.12, "end": 0.45, "text": "あ", "viseme": "a" }],
  "events": [{ "at": 0.0, "event": "speak" }, { "at": 0.48, "event": "interrupt" }]
}
```

普通话、日语或英语参考文本也可经可选工具转换为上述 JSON，例如 `uv run --locked training/align.py voice.wav transcript.txt timed.json --lang zh`（`--lang` 支持 `zh` / `ja` / `en`）。使用本地音素级 CTC 强制对齐（普通话使用 `wav2vec2-lv-60-espeak-cv-ft` + `cn2an`/`pypinyin-g2pW`，英语使用 `Peacockery/hubert-base-phoneme-en` + `BSD-2-Clause cmudict-espeak-ipa`，日语使用 `japanese-hubert-base-phoneme-ctc-v2` + `pyopenjtalk-plus`），单段支持 0.3–24 秒。

## 训练、发布和验证

仓库提供根目录 `justfile`（通过 `just --list` 查看全部分组命令）：

```sh
just setup
just fetch
just build-c
just train
uv run --locked hf auth login
just publish YOUR_NAMESPACE/pyoko-acoustic training/runs/acoustic --create-private
just check
just bench
```

`just check` 会串联格式检查（`just fmt-check`）、静态检查（Clippy / `cbindgen --verify` / `cargo doc` / `ruff check` / `deno check`）与全量测试（Rust Workspace、独立 `bindings/wasm`、Deno Web SDK 与 Python 训练模块测试）。

数据集与教师清单声明于 [training/recipes/](training/recipes/)（默认配方 [acoustic.toml](training/recipes/acoustic.toml)，另预留 `nc` 扩展配方 [nc.toml](training/recipes/nc.toml)；可通过 `just fetch --recipe <name>` / `just train --recipe <name> --cache-dir training/runs/acoustic` 复用特征缓存并在独立输出目录导出）。

仓库用 uv 管理 Python 3.14 和锁文件（[pyproject.toml](pyproject.toml) 默认涵盖训练、对齐、Hugging Face CLI 与 Ruff 开发工具）。锁文件覆盖 Windows 与 Linux x86-64 以及 macOS Apple Silicon。

训练使用 Hugging Face CLI 下载固定修订的多说话人与角色配音语料：普通话金标区间语料 [THCHS-30](https://www.openslr.org/18)（2 分片，`Apache-2.0`）、人工校对拼音多说话人语料 [AISHELL-3](https://huggingface.co/datasets/AISHELL/AISHELL-3)（100 位训练说话人 + 5 位隔离测试说话人，`Apache-2.0`）、角色情感配音语料 [CSEMOTIONS](https://huggingface.co/datasets/ATH-MaaS/CSEMOTIONS)（`Apache-2.0`）与 15 分片说话人隔离普通话语料 [Common Voice 17.0 ZH](https://huggingface.co/datasets/masuidrive/cv-corpus-17.0-zh-CN-client_id-grouped)（`CC0-1.0`），日语朗读语料 [Common Voice 8.0 JA](https://huggingface.co/datasets/japanese-asr/ja_asr.common_voice_8_0)（仅训练并预留隔离行，`CC0-1.0`）、24 分片说话人隔离 [Common Voice 17.0 JA](https://huggingface.co/datasets/masuidrive/cv-corpus-17.0-ja-client_id-grouped)（`CC0-1.0`）与 15 分片角色配音语料 [AItuber-Persona-Voices-JA](https://huggingface.co/datasets/kizuna-intelligence/AItuber-Persona-Voices-JA)（`CC-BY-4.0`），英语多口音朗读、众包及角色配音语料 [LibriSpeech ASR](https://huggingface.co/datasets/openslr/librispeech_asr)（`CC-BY-4.0`）、32 分片说话人隔离 [Common Voice 1.0 EN](https://huggingface.co/datasets/masuidrive/cv-corpus-1.0-en-client_id-grouped)（`CC0-1.0`）、109 说话人 [VCTK 16kHz](https://huggingface.co/datasets/saeedzou/vctk-16khz)（`CC-BY-4.0`）与角色配音 [LAION Character Voices](https://huggingface.co/datasets/laion/character-voices)（`CC-BY-4.0`），开源环境噪声子集 [musan-noise](https://huggingface.co/datasets/bilguun/musan-noise)（`free-sound` Public Domain 与 `sound-bible` Public Domain/`CC-BY-3.0`，用于训练集分级波形信噪比混音及非语音负样本），以及仅用于零训练 CTC 跨域保留盲测的 [FLEURS](https://huggingface.co/datasets/google/fleurs) validation 分片（`CC-BY-4.0`，含 `cmn_hans_cn` / `ja_jp` / `en_us`），配套 `Apache-2.0` 对齐模型（[日语 HuBERT 音素模型](https://huggingface.co/prj-beatrice/japanese-hubert-base-phoneme-ctc-v2)、[英语 HuBERT ARPAbet 音素模型](https://huggingface.co/Peacockery/hubert-base-phoneme-en)、[eSpeak IPA 音素模型](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft)）、[cmudict-espeak-ipa](https://huggingface.co/datasets/acojaco/cmudict-espeak-ipa)（`BSD-2-Clause`）与中文 `g2pW`。PyTorch（支持 CUDA、Intel Arc XPU 与 CPU 自动选择，默认启用 `bfloat16` 混合精度与异步双缓冲预取）结合 `torchaudio` 音素强制对齐与境界校正、教师帧级软概率蒸馏、干净语音特征监督下的分级混噪与难负样本精选的非语音负样本抑制、英语闭合双元音右边界收紧、闭唇/发声平衡加权 BCE 损失、尾段 20 轮 Model EMA 与对称分组 `int8` STE-QAT、零相训练期高通/带通鲁棒增强以及在线 VTLP（±5.5% 梅尔频弯）/ 软衰减 SpecAugment 时频遮蔽 / 麦端低频衰减 / 频响噪声增强训练 70 维对数梅尔+倒谱+差分因果 SwiGLU-TCN，并按固定 `PYKO` 格式（v1 版本化头部 + 对称分组 `int8`，`group = 32`, `f16` 缩放因子，`192` 通道 5 层 + LayerNorm，`9` 维输出含耳语感知 `voice` 与 `30 ms` 声学前瞻）导出。训练特征提取与 `Dsp` 基线通过 `pyoko-c` C ABI 由同一份 Rust 代码提供。`training/runs/acoustic` 中包含静态权重、模型卡和指标。可用 `Micro::from_bytes` 或离线 CLI 的 `--weights` 加载新模型，也可替换 `assets/acoustic.pyk` 后重编译。 [FLEURS](https://huggingface.co/datasets/google/fleurs) · [THCHS-30](https://www.openslr.org/18) · [AISHELL-3](https://huggingface.co/datasets/AISHELL/AISHELL-3) · [CSEMOTIONS](https://huggingface.co/datasets/ATH-MaaS/CSEMOTIONS) · [Common Voice 17.0 ZH](https://huggingface.co/datasets/masuidrive/cv-corpus-17.0-zh-CN-client_id-grouped) · [Common Voice 8.0 JA](https://huggingface.co/datasets/japanese-asr/ja_asr.common_voice_8_0) · [Common Voice 17.0 JA](https://huggingface.co/datasets/masuidrive/cv-corpus-17.0-ja-client_id-grouped) · [AItuber-Persona-Voices-JA](https://huggingface.co/datasets/kizuna-intelligence/AItuber-Persona-Voices-JA) · [LibriSpeech ASR](https://huggingface.co/datasets/openslr/librispeech_asr) · [Common Voice 1.0 EN](https://huggingface.co/datasets/masuidrive/cv-corpus-1.0-en-client_id-grouped) · [VCTK 16kHz](https://huggingface.co/datasets/saeedzou/vctk-16khz) · [LAION Character Voices](https://huggingface.co/datasets/laion/character-voices) · [musan-noise](https://huggingface.co/datasets/bilguun/musan-noise) · [日语 HuBERT 音素模型](https://huggingface.co/prj-beatrice/japanese-hubert-base-phoneme-ctc-v2) · [英语 HuBERT ARPAbet 音素模型](https://huggingface.co/Peacockery/hubert-base-phoneme-en) · [eSpeak IPA 音素模型](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft) · [cmudict-espeak-ipa](https://huggingface.co/datasets/acojaco/cmudict-espeak-ipa)

内置模型和源码使用 [MIT](LICENSE-MIT) 或 [Apache-2.0](LICENSE-APACHE)。随模型保存的弱标签验证指标和数据来源见 [模型卡](assets/README.md) 与 [metrics.json](assets/metrics.json)。
