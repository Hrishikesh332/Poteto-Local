<p align="center">
  <img src="handsfree/docs/media/mono/hero.png" width="100%" alt="Handsfree: control your computer and your home with one command. Every model runs on your own machine.">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/runs-100%25%20local-000000?style=flat-square" alt="Runs 100% local">
  <img src="https://img.shields.io/badge/models-AMD%20Lemonade-000000?style=flat-square" alt="Models served by AMD Lemonade">
  <img src="https://img.shields.io/badge/Rust-1.90%2B-000000?style=flat-square" alt="Rust 1.90+">
  <img src="https://img.shields.io/badge/Windows%20%C2%B7%20macOS-000000?style=flat-square" alt="Windows and macOS">
  <img src="https://img.shields.io/badge/license-Apache--2.0-000000?style=flat-square" alt="Apache-2.0">
</p>

<p align="center">
  <b>Poteto Local</b> · built at LOCAL HACK, Copernicus Berlin x AMD · the app is <b>Handsfree</b>, in <a href="handsfree"><code>handsfree/</code></a>
</p>

<p align="center">
  <img src="handsfree/docs/media/mono/command.gif" width="320" alt="Typing a command into the Handsfree button: it opens Notes and types hello">
</p>

---

## Motivation

A computer can already do almost anything you ask. The hard part is asking: a mouse, a keyboard and a screen full of small targets. For someone with low vision, a tremor or RSI, opening an app, filling in a form or reading a long page is slow and tiring, and often means asking another person for help.

Voice assistants and AI agents promise to fix this, but they come with a trade. Your screen, your files and your voice go to someone else's server, and the agent clicks on your behalf with no clear line between "look" and "pay". The people who would gain the most from automation are also the ones who can least afford an agent that sends the wrong email or presses the wrong button.

We wanted the opposite: **an operator you can trust because you can check it.** It runs on your own machine, it asks before anything risky, and it keeps a record you can replay.

## The problem

<p align="center">
  <img src="handsfree/docs/media/mono/problem.png" width="100%" alt="Three problems: a mouse and keyboard shut people out; AI agents send your screen to the cloud; they act first and can't show their work">
</p>

| | Today | With Handsfree |
|---|---|---|
| **Access** | Mouse, keyboard and small click targets | One command, typed or spoken, in English or German |
| **Privacy** | Screenshots, files and voice go to a cloud model | Every model runs on the machine in AMD Lemonade. Nothing leaves the house |
| **Control** | The model decides what is safe to click | A fixed kernel decides. Risky actions wait for Enter or a click |
| **Proof** | No reliable record of what happened | Every event in a hash-chained log that `handsfree replay` checks offline |

## What it is

You start it with `handsfree`, then type or say a command into the small button in the corner. That is the only way in: there is no app window. A soft glow around the screen shows what it is doing, and anything risky waits for your OK.

Three promises hold for every request:

1. **Local.** Speech, understanding, planning, vision and voice all run on your machine.
2. **Asks first.** The risk level comes from the action, not the model, and money and passwords are never automated.
3. **Proves it.** Each event is chained to the one before it, so any change to the log is caught.

## See it work

<table>
  <tr>
    <td width="50%"><img src="handsfree/docs/media/mono/drawing-pad.gif" alt="The drawing pad drawing and explaining the water cycle"></td>
    <td width="50%"><img src="handsfree/docs/media/mono/robot-home.gif" alt="The simulated home: the living room light turns on and the vacuum starts cleaning"></td>
  </tr>
  <tr>
    <td align="center"><sub><b>Learn visually.</b> "The water cycle", drawn and narrated by a local model</sub></td>
    <td align="center"><sub><b>Run your home.</b> Living room light on, then the vacuum cleans the room</sub></td>
  </tr>
</table>

### Baby cam

<p align="center">
  <img src="handsfree/docs/media/mono/baby-cam.gif" width="760" alt="The baby cam live: the vision model boxes each child and raises alerts as one climbs out of the crib">
</p>

A local vision model looks at the nursery feed every few seconds, draws a labelled box for each child and answers yes or no to a few questions: climbing the rail, out of the crib, falling, face covered. Fixed rules turn those answers into a risk level, so **the model describes and the rules decide**. A high risk is spoken right away, shown on screen and written to the audit log. The video never leaves the house.

<details>
<summary><b>Close-up</b>: an alert as a child climbs over the crib rail</summary>
<br>
<img src="handsfree/docs/media/mono/baby-cam.png" width="800" alt="The baby cam during an alert: boxes for a child climbing over the crib and a child standing inside it">
</details>

## Use cases

| | |
|---|---|
| **Use a computer without a mouse** | For people with low vision, tremor or RSI. It opens apps, types, clicks buttons by name and reads the screen aloud. |
| **Learn anything visually** | It draws a step-by-step diagram on a drawing pad and talks you through it. You can also sketch something and ask it to explain your drawing. |
| **Run your home** | Lights, stove, kettle, blinds, scenes like "good night" or "movie", a robot vacuum, and a home robot that fetches things. Shown here in a MuJoCo simulation of a home. |
| **Watch the nursery** | A local vision model watches the baby cam and raises an alert when a child climbs the rail, gets out of the crib or falls. |
| **Browse the web** | Search, open pages and fill in forms, with each field read back before anything is submitted. |
| **Remember things** | It saves facts you ask it to remember, such as a contact's email or a routine, and looks them up later. |
| **English and German** | It detects the language of every request and replies in the same language. |
| **Build on it** | The desktop actions are an MCP server, and a GAIA custom agent is included. |

## How it works

<p align="center">
  <img src="handsfree/docs/media/mono/architecture.png" width="100%" alt="Handsfree, high level: speech becomes a proposal, a pure kernel decides by tier, actuators act and verify, every event lands in a hash-chained transcript">
</p>

### The cheapest path first

<p align="center">
  <img src="handsfree/docs/media/mono/cascade.gif" width="100%" alt="Animation: four requests pass through shortcuts, grammar, embeddings, router and planner, each stopping at the cheapest stage that understands it">
</p>

Your own shortcuts run first, then the built-in grammar (no model, about 0.3 ms), then an embedding match, then a small router model. The large planner only sees what nothing cheaper understood, so most commands never wait for a big model.

### Where each model runs

<p align="center">
  <img src="handsfree/docs/media/mono/hardware.png" width="100%" alt="One AMD Ryzen AI PC: speech to text, embeddings and router on the NPU; planning and vision on the iGPU; speech out on the CPU">
</p>

| Job | `amd-npu` profile | `amd-gpu` profile |
|---|---|---|
| Speech to text | `whisper-v3-turbo-FLM` · NPU | `Whisper-Large-v3-Turbo` · iGPU |
| Embeddings | `embed-gemma-300m-FLM` · NPU | `Qwen3-Embedding-0.6B-GGUF` · iGPU |
| Router | `d3-lite-FLM` · NPU | `Laya-GGUF` · iGPU |
| Planning and vision | `Gemma-4-26B-A4B-it-GGUF` · iGPU | `Qwen3.5-9B-GGUF` · iGPU |
| Speech out | `kokoro-v1` · CPU | `kokoro-v1` · CPU |

There is also a `mac-lemonade` profile, plus `ollama-dev` as a fallback for development. With `profile = "auto"`, Handsfree picks the profile from what the server offers: NPU models mean `amd-npu`, otherwise `amd-gpu`.

## Why you can trust it

<p align="center">
  <img src="handsfree/docs/media/mono/tiers.gif" width="100%" alt="Animation: actions land on their risk level; reading runs silently, opening is announced, quitting waits for Enter, paying is refused">
</p>

Every action passes through one pure function, `kernel::step(state, event) -> (state, effects)`. It does no I/O and reads no clock, so the same events always lead to the same decisions.

| Level | What happens |
|---|---|
| **T0** | Runs silently (reading, looking) |
| **T1** | Runs, then says what it did (open, type) |
| **T2** | Reads the action back and waits for Enter or a click (Save, Submit, quit) |
| **T3** | Always needs a key press or a click; auto mode never covers it |
| **Refused** | Never runs: payments, card numbers, passwords |

- **The level comes from the target, not the tool.** Approving "Save" can never click "Pay".
- **Text read from a page, file or the screen raises the level by one.** A web page can't talk it into anything.
- **Each approval is bound to the SHA-256 of the exact action.** If anything changes, the approval no longer matches.

<p align="center">
  <img src="handsfree/docs/media/mono/replay.gif" width="100%" alt="Animation: six events chained by hash; editing one breaks every link after it, and handsfree replay reports the break">
</p>

**Every event goes into a hash-chained transcript.** `handsfree replay` re-runs the kernel offline, checks that it makes exactly the same decisions, and catches any edit to the log.

<p align="center">
  <img src="handsfree/docs/media/mono/safety.png" width="560" alt="The Safety tab: every action with its risk level">
</p>

## Quick start

You need Rust 1.90+ and [Lemonade Server](https://github.com/lemonade-sdk/lemonade/releases).

```bash
cd handsfree
```

```bash
cargo build --release
```

```bash
./target/release/handsfree setup
```

```bash
./target/release/handsfree
```

`setup` shows the models and their download size, asks first, then downloads them through Lemonade. `handsfree doctor` checks everything, and `--dry-run` describes actions without performing them. On macOS, grant Accessibility, Automation and Microphone access when asked.

### Models on another machine

Lemonade can run on a separate AMD Ryzen AI box, for example over a private Tailscale network, while Handsfree runs on your laptop. Point `config.toml` at it and put the key in an environment variable:

```toml
[server]
base_url = "http://<amd-box>:13305/v1"
api_key_env = "LEMONADE_API_KEY"
```

Keep that port on a private network and protect it with an API key: Lemonade itself serves anyone who can reach it.

<details>
<summary><b>Settings page</b></summary>
<br>
<img src="handsfree/docs/media/mono/settings.png" width="560" alt="Handsfree settings: overview with models and their status">
</details>

## Project layout

| Path | What it is |
|---|---|
| `handsfree/crates/kernel` | Pure control kernel: tiers, approval digests, auto mode, transcript and replay |
| `handsfree/crates/handsfree` | The assistant: voice, grammar (EN/DE), router, planner, baby cam, local web pages |
| `handsfree/crates/browser` | Edge/Chrome control over CDP with read-back |
| `handsfree/crates/hands` | Desktop actions for Windows and macOS, plus the MCP server |
| `handsfree/crates/robot` | Home robots and smart devices as tools |
| `handsfree/crates/lemonade` | Lemonade client and NPU rules |
| `handsfree/crates/overlay` | Floating button, display window and screen glow |
| `handsfree/sim/homesim` | The simulated home (MuJoCo) |
| `handsfree/gaia/handsfree` | GAIA custom agent |
| `handsfree/docs/media/src` | Script that draws the diagrams in this README |

## Status

- **macOS (Apple Silicon) with Lemonade:** the kernel (unit and property tests), the command button, the drawing pad, the baby cam and the home simulation.
- **AMD Ryzen AI 9 HX PRO 370 with Lemonade 2026.49.0, reached over Tailscale:** speech to text, speech out, embeddings and the router answer correctly with the `amd-gpu` profile. `Gemma-4-26B-A4B-it-GGUF` (16.9 GB) does not fit in the 15 GB the iGPU can use on a 32 GB machine, so that machine uses `Qwen3.5-9B-GGUF` for planning and vision.
- **Not yet run:** Windows desktop actions and the NPU (`-FLM`) models. The whole workspace compiles for Windows with no errors or warnings.

### Models used on the AMD machine

AMD Ryzen AI 9 HX PRO 370, Lemonade 2026.49.0, `amd-gpu` profile:

| Model | Job | Runs on |
|---|---|---|
| `Whisper-Large-v3-Turbo` | Speech to text | iGPU (whisper.cpp) |
| `Qwen3-Embedding-0.6B-GGUF` | Command matching (embeddings) | iGPU (llama.cpp) |
| `Laya-GGUF` | Router | iGPU (llama.cpp) |
| `Qwen3.5-9B-GGUF` | Planning, vision, baby cam | iGPU (llama.cpp) |
| `kokoro-v1` | Speech out | CPU |

The diagrams are illustrations drawn by [`make_figures.py`](handsfree/docs/media/src/make_figures.py); the GIFs of the button, drawing pad, home and baby cam are screen recordings of the real app, shown in grayscale.

## License

Apache-2.0
