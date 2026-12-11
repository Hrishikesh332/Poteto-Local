# Handsfree

**Control your computer, and your home, with one command. Every AI model runs locally in [AMD Lemonade](https://github.com/lemonade-sdk/lemonade). Nothing leaves the machine.**

Handsfree is for people who find a mouse and keyboard hard to use, including people with low vision, tremor or RSI. It runs on **Windows** (main target: Ryzen AI PCs) and **macOS**, in **English and German**.

<p align="center">
  <img src="docs/media/command.gif" width="300" alt="Typing a command into the Handsfree button: it opens Notes and types hello">
</p>

You start it with `handsfree`, then type or say a command into the small button in the corner. There is no app window. A screen-edge glow shows what Handsfree is doing, and risky actions wait for your OK.

## What it does

| | |
|---|---|
| **Desktop control** | Opens apps, types, clicks buttons by name, reads the screen aloud, fills in forms over CDP. 25 desktop actions on Windows and macOS. |
| **Drawing pad** | Draws a step-by-step diagram and narrates it. You can also sketch and ask it to explain your drawing. |
| **Smart home and robots** | Lights, appliances, blinds, a vacuum and home robots, in a MuJoCo simulation. |
| **Baby cam** | The vision model watches a nursery feed, and fixed rules flag climbing, falling or a covered face. The video never leaves the house. |
| **Expense form** | Reads a receipt, fills the form field by field, saves it and logs it to CSV. Every step is checked and replayable. |
| **GAIA and MCP** | The desktop actions are an MCP server, and a GAIA custom agent is included. |

<table>
  <tr>
    <td width="50%"><img src="docs/media/drawing-pad.gif" alt="The drawing pad drawing and explaining the water cycle"></td>
    <td width="50%"><img src="docs/media/robot-home.gif" alt="The simulated home: the living room light turns on and the vacuum starts cleaning"></td>
  </tr>
  <tr>
    <td align="center"><sub>"The water cycle", drawn and narrated by a local model</sub></td>
    <td align="center"><sub>Living room light on, then the vacuum cleans the room</sub></td>
  </tr>
</table>

## How it works

![Handsfree, high level](docs/architecture.png)

Each request takes the cheapest path that works: your shortcuts, then the built-in grammar (no model, about 0.3 ms), then an embedding match, then a router model, and the planner LLM only as a last resort.

| Job | Model (`amd-npu` profile) | Runs on |
|---|---|---|
| Speech to text | `whisper-v3-turbo-FLM` | NPU |
| Embeddings | `embed-gemma-300m-FLM` | NPU |
| Router | `d3-lite-FLM` | NPU |
| Planning and vision | `Gemma-4-26B-A4B-it-GGUF` | iGPU |
| Speech out | `kokoro-v1` | CPU |

There are also `amd-gpu` and `mac-lemonade` profiles, plus `ollama-dev` as a fallback for development. `auto` picks the right one.

## Safe by design

<img src="docs/media/safety.png" width="560" alt="The Safety tab: every action with its risk level">

Every action passes through one pure function, `kernel::step(state, event) -> (state, effects)`. It does no I/O, so the same events always lead to the same decisions.

| Level | Behaviour |
|---|---|
| **T0** | Runs silently (reading, looking) |
| **T1** | Runs, then says what it did (open, type) |
| **T2** | Reads the action back and waits for Enter or a click (Save, Submit, quit) |
| **T3** | Always needs a key or a click; auto mode never covers it |
| **Refused** | Never runs: payments, card numbers, passwords |

- **The level comes from the target, not the tool.** Approving "Save" can never click "Pay".
- **Text read from a page, file or the screen raises the level by one.** A web page can't talk Handsfree into anything.
- **Each approval is bound to the SHA-256 of the exact action.** If anything changes, the approval no longer matches.
- **Every event goes into a hash-chained transcript.** `handsfree replay` re-runs the kernel offline and catches any edit.

## Quick start

You need Rust 1.90+ and [Lemonade Server](https://github.com/lemonade-sdk/lemonade/releases).

```bash
cargo build --release
```

```bash
./target/release/handsfree setup
```

```bash
./target/release/handsfree
```

`setup` shows the models and their download size, asks first, then downloads them through Lemonade. `handsfree doctor` checks everything, and `--dry-run` describes actions without performing them. On macOS, grant Accessibility, Automation and Microphone access when asked. Every option is in [config/handsfree.example.toml](config/handsfree.example.toml).

<details>
<summary><b>Settings page</b></summary>
<br>
<img src="docs/media/settings.png" width="560" alt="Handsfree settings: overview with models and their status">
</details>

## Project layout

| Path | What it is |
|---|---|
| `crates/kernel` | Pure control kernel: tiers, approval digests, auto mode, transcript and replay |
| `crates/handsfree` | The assistant: voice, grammar (EN/DE), router, planner, local web pages |
| `crates/browser` | Edge/Chrome control over CDP with read-back |
| `crates/hands` | Desktop actions for Windows and macOS, plus the MCP server |
| `crates/robot` | Home robots and smart devices as tools |
| `crates/lemonade` | Lemonade client and NPU rules |
| `crates/overlay` | Floating button, display window and screen glow |
| `sim/homesim` | The simulated home (MuJoCo) |
| `gaia/handsfree` | GAIA custom agent |

## Status

Tested on macOS (Apple Silicon): the kernel (unit and property tests), the expense demo end to end with Chrome, MCP, the overlay, the drawing pad and the home simulation. The whole workspace compiles for Windows with no errors or warnings. It has **not yet run on Windows or a Ryzen AI NPU**.
