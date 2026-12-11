# Poteto Local

**The local operator you can trust.** Control your computer and your home with one command. Every AI model runs on your own machine in [AMD Lemonade](https://github.com/lemonade-sdk/lemonade): no cloud, no account, nothing leaves the house.

Built at LOCAL HACK, Copernicus Berlin x AMD. The app is called **Handsfree** and lives in [`handsfree/`](handsfree).

<p align="center">
  <img src="handsfree/docs/media/command.gif" width="300" alt="Typing a command into the Handsfree button: it opens Notes and types hello">
</p>

You start it with `handsfree`, then type or say a command into the small button in the corner. That is the only way in. There is no app window. A soft glow around the screen shows what it is doing, and anything risky waits for your OK.

## Use cases

| | |
|---|---|
| **Use a computer without a mouse** | For people with low vision, tremor or RSI. It opens apps, types, clicks buttons by name and reads the screen aloud. |
| **Learn anything visually** | It draws a step-by-step diagram on a drawing pad and talks you through it. You can also sketch something and ask it to explain your drawing. |
| **Run your home** | Lights, stove, kettle, blinds, scenes like "good night" or "movie", a robot vacuum, and a home robot that fetches things. Shown here in a MuJoCo simulation of a home. |
| **Watch the nursery** | A local vision model watches the baby cam and raises an alert when a child climbs the rail, gets out of the crib or falls. The video never leaves the house. |
| **Browse the web** | Search, open pages and fill in forms, with each field read back before anything is submitted. |
| **Remember things** | It saves facts you ask it to remember, such as a contact's email or a routine, and looks them up later. |
| **English and German** | It detects the language of every request and replies in the same language. |
| **Build on it** | The desktop actions are an MCP server, and a GAIA custom agent is included. |

<table>
  <tr>
    <td width="50%"><img src="handsfree/docs/media/drawing-pad.gif" alt="The drawing pad drawing and explaining the water cycle"></td>
    <td width="50%"><img src="handsfree/docs/media/robot-home.gif" alt="The simulated home: the living room light turns on and the vacuum starts cleaning"></td>
  </tr>
  <tr>
    <td align="center"><sub><b>Drawing pad:</b> "the water cycle", drawn and narrated by a local model</sub></td>
    <td align="center"><sub><b>Home:</b> living room light on, then the vacuum cleans the room</sub></td>
  </tr>
</table>

### Baby cam

<p align="center">
  <img src="handsfree/docs/media/baby-cam.png" width="800" alt="The baby cam during a live alert: the model boxes a baby looking out of the crib and the risk level is Needs attention">
</p>

The vision model looks at the feed every few seconds, draws a labelled box for each child and answers yes or no to a few questions: climbing the rail, out of the crib, falling, face covered. Fixed rules turn those answers into a risk level, so **the model describes and the rules decide**. A high risk is spoken right away, shown on screen and written to the audit log. *The camera video is hidden in these captures.*

<details>
<summary><b>Watch it live</b>: the risk level moving between Alert, Needs attention and All calm</summary>
<br>
<img src="handsfree/docs/media/baby-cam.gif" width="760" alt="The baby cam: the vision model labels each child, and the risk level moves between Alert, Needs attention and All calm">
</details>

## How it works

![Handsfree, high level](handsfree/docs/architecture.png)

Each request takes the cheapest path that works: your own shortcuts, then the built-in grammar (no model, about 0.3 ms), then an embedding match, then a router model. The planner LLM is used only when nothing cheaper understands the request.

| Job | Model (`amd-npu` profile) | Runs on |
|---|---|---|
| Speech to text | `whisper-v3-turbo-FLM` | NPU |
| Embeddings | `embed-gemma-300m-FLM` | NPU |
| Router | `d3-lite-FLM` | NPU |
| Planning and vision | `Gemma-4-26B-A4B-it-GGUF` | iGPU |
| Speech out | `kokoro-v1` | CPU |

There are also `amd-gpu` and `mac-lemonade` profiles, plus `ollama-dev` as a fallback for development. `auto` picks the right one.

## Why trust it

<img src="handsfree/docs/media/safety.png" width="560" alt="The Safety tab: every action with its risk level">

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
- **Every event goes into a hash-chained transcript.** `handsfree replay` re-runs the kernel offline and catches any edit.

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

<details>
<summary><b>Settings page</b></summary>
<br>
<img src="handsfree/docs/media/settings.png" width="560" alt="Handsfree settings: overview with models and their status">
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

## Status

Tested on macOS (Apple Silicon) with Lemonade: the kernel (unit and property tests), the command button, the drawing pad, the baby cam and the home simulation. The whole workspace compiles for Windows with no errors or warnings. It has **not yet run on Windows or a Ryzen AI NPU**.

## License

Apache-2.0
