# Handsfree readiness plan

How we get Handsfree to a demo that wins **LOCAL HACK, Copernicus Berlin x
AMD**, and then to a product that holds up on real hardware. Every claim has a
test.

Sources:
- [HACKATHON.md](../../HACKATHON.md): the pitch, the demo, the must-ship list and the cuts. **For the event, it decides scope.**
- [Research report](../../reports/Local%20voice%20AI%20computer%20control.md): the architecture and phase exit tests.
- An audit of the code as it stands, and voice research (section 4).

## 1. The standard

### At the hackathon (must hold on demo day)

| # | Standard | Measured by |
|---|---|---|
| H1 | The expense demo runs end to end on the Ryzen AI PC: voice request → spoken action → yes/Enter → verified write → `expenses.csv` row → transcript. | Run it 10 times in a row with no failure |
| H2 | Every mutation passes one policy gate. Approval binds to a digest of the exact action. T3 always asks, even in auto mode. | Property tests on the kernel |
| H3 | With Wi-Fi off, the transcript replays offline with the same actions and the same result. | Live replay test, plus a hash check |
| H4 | Fully local: nothing leaves the machine. | Packet capture during a demo run |
| H5 | Voice works in **English and German** on the happy path. Grammar commands give first audio within about 1.5 s. | Stopwatch log from `--timings` |

### After the hackathon (product bar)

| # | Standard | Measured by |
|---|---|---|
| S1 | At least 90% correct on a private 200-utterance set (English and German) | `handsfree eval` |
| S2 | Planner commands give first audio within 2.5 s on Ryzen AI | Latency probes |
| S3 | Every action tested for real on Windows and macOS | Per-OS action check list |
| S4 | Usable by voice alone by someone with no mouse | Scripted run, plus one real user |
| S5 | Clean machine to working: install Lemonade → `handsfree setup` → `handsfree` | Clean-machine run |

## 2. Where we are against the must-ship list

Status on 2026-12-11. "Run" means run for real on the Mac test bench
(headless Chrome, Ollama standing in for Lemonade); nothing has run on the
Ryzen AI PC yet.

| Must ship (HACKATHON.md) | Status | Evidence |
|---|---|---|
| Kernel: `Event`, `Effect`, `Proposal`, `Target`, digest, pure `step()` | **Done.** `crates/kernel`, no I/O. All six HACKATHON.md rules: template read-back, tier from the resolved target, stale target fails closed, Enter approves T2, approvals and auto mode in the chain, auto mode by exact phrase plus a second confirmation, always expiring | Unit tests plus a property test over 300 random sessions |
| Browser CDP actuator | **Done.** `crates/browser`: Edge first on Windows, then Chrome; its own profile; snapshot ids; fill/select/check/click with read-back | Run against the demo page in headless Chrome |
| Allowlisted shell actuator | **Done, stricter:** typed workspace operations (list, read, append a CSV row, file a document), no shell at all. Paths are confined to the workspace folder | Unit tests: `..`, absolute paths and symlinks out are refused; CSV cells defused |
| Expense demo page, receipt fixture, verify-after-write | **Done.** `handsfree demo`; `file_receipt` runs 11 checked actions | Run: one CSV row, receipt filed, the page says "Expense saved" |
| Approval gate, hash-chained transcript, offline replay | **Done.** `replay --show` re-runs the kernel; `replay --rerun` re-runs the actions against a reset demo with no model and compares file hashes. Head hash printed after every request | Run: RERUN OK twice, still one row. An edited transcript fails |
| Voice in and out on the happy path | **Done in code:** hold-to-talk (Right Alt on Windows, Right Option on Mac, configurable), English and German detection, German read-backs and replies, `--timings` | Key logic unit-tested with a fake keyboard. **Not pressed on a real keyboard yet** |
| Lemonade models on NPU and iGPU | Done in code: profiles, pinning, `handsfree setup` | **Run once on the real Ryzen AI PC** (step 0) |

Cut for the event (as HACKATHON.md says): wake word, always-on listening,
GAIA, lock-screen use, broad native app control, packaging. The code for
some of these stays, but nobody spends time on it before the demo.

## 3. Hackathon build order

This follows HACKATHON.md's order. Owners P1–P4 are from its team split.
Steps 1–4 are the product. Step 5 makes it shine. If step 5 slips, the
demo still runs with typed input.

| Step | Work | Owner | Done when |
|---|---|---|---|
| 0 | **Bring up the Ryzen AI PC first.** Install Lemonade, run `handsfree setup` and `handsfree doctor`. Confirm the three NPU models stay pinned while the planner loads on the iGPU. | P3 | `doctor` shows every model as ready |
| 1 | **Freeze the kernel wire types** (`Event`, `Effect`, `Proposal`, `Snapshot`, `Digest`) in a new `crates/kernel`, with `step(state, event) -> (state, effects)` and no I/O. Move tier and approval logic out of `agent.rs` into it. | P1 | Types merged. Everyone builds against them |
| 2 | **Vertical slice:** one proposed action, one approval, one verified write through CDP. | P1, P2 | A test types into a local page and reads the value back |
| 3 | **Expense flow end to end:** local form page, receipt fixture, CSV append through the allowlisted shell actuator, and the transcript shown. | P2, P4 | H1 passes in typed mode |
| 4 | **Replay:** the transcript becomes the event log. Replay feeds it back through `step()` and compares the effects and hashes. Add the digest check and auto mode (logged entry and exit, T3 never covered). | P1, P4 | H2 and H3 pass with Wi-Fi off |
| 5 | **Voice on the happy path, English and German:** hold-to-talk key, auto language detection, a reply in the same language, and `--timings`. | P3 | H5 passes in both languages |
| Stretch | One native action through `open-computer-use` (expense summary into Notes). Timebox: 30 minutes. | P4 | Works, or dropped |

Steps 1–5 are in the code. Steps 0 and the H1/H3/H5 measurements need the
Ryzen AI PC. Run there, in this order:

```bash
handsfree setup && handsfree doctor
handsfree demo
handsfree --timings          # hold Right Alt: "File this receipt in my expense form."
handsfree replay --show --rerun
handsfree eval --timings
```

**Key binding:** HACKATHON.md says "Hold Option", but Option is a Mac key and the demo machine is a Windows Ryzen AI PC. Done: **Right Alt** on Windows and **Right Option** on Mac, set by `voice.talk_key`. Short taps (under 150 ms) and AltGr chords (typing `@` or `€` on a German layout) are ignored.

## 4. Voice: English and German, and Fish Audio

### What was asked for

Fish Audio's voice ("Fish studio"), ideally **Drama 3**, with low latency, in
English and German.

### What the research found

| Model | German | Licence | Size | Where it runs | First audio (measured) |
|---|---|---|---|---|---|
| **Fish Audio Drama 3** | **Not listed or evaluated.** Published samples and evals cover EN, ZH, JA, FR, ES | Fish Audio Community License: free under US$500k revenue, no hosted service | 35B MoE, 3B active. int4 about 21–23 GB | SGLang (NVIDIA CUDA), MLX (Mac, 48 GB+), audio.cpp (CUDA, CPU, Vulkan; 16/24 GB untested). **No ROCm, not in Lemonade** | 89 ms on an H200. **0.18 s on an M4 Max 64 GB** (MLX 4-bit). Nothing on AMD |
| **Fish Audio S2 Pro** | **Yes**, Tier 2 of 80+ languages. No German quality numbers | Fish Audio Research License: **non-commercial only** | About 5B (4B + 0.4B) | SGLang (CUDA) only, officially | About 100 ms on an H200. No consumer numbers |
| Fish Audio cloud API | Yes | Paid | n/a | Cloud | About 321 ms. **Breaks "fully local"** |
| `kokoro-v1` (in Lemonade, today) | **No** official German voice | Apache-2.0 | 0.35 GB | CPU, through Lemonade | About 64–90 ms on Apple Silicon |
| `MOSS-TTS-Local` (in Lemonade) | **Yes** (MOSS family: 20 languages including German) | Check the model card | 8.5 GB | Through Lemonade | Unmeasured. The MOSS Realtime variant claims 180 ms |
| Qwen3-TTS | Yes, auto-detects language | Apache-2.0 | Small | Not in Lemonade. Needs its own runtime | About 97 ms claimed, unverified |

### Fish Audio builds that run locally

| Build | Size | Runs on AMD | Best measured speed | German | Licence | API |
|---|---|---|---|---|---|---|
| **S2 Pro GGUF via audio.cpp** | Q4_K about 4.5 GB (about 7 GB in use) | Vulkan claimed. Measured only on NVIDIA | First audio 0.14–0.31 s, about real time (RTX 5060 Ti 16 GB, CUDA) | Yes (Tier 2), not measured | Research (non-commercial) | `POST /v1/audio/speech`, SSE streaming |
| S2 Pro via s2.cpp | Q4_K_M 3.6 GB, Q2_K 2.6 GB | Vulkan claimed ("for AMD/Intel"), untested | None published | Not stated | Research | Its own `/generate` |
| S2 Pro GGUF via llama.cpp (moonbox) | Q4_K_M 2.5 GB + 2.05 GB mmproj | Vulkan claimed, untested | RTF 0.77 (RTX 3080 Laptop) | Tier 2 | Research | `/tts` |
| **Drama 3 Q4_K_S via audio.cpp Vulkan** | 24.6 GB. Needs 32 GB+ for the GPU | **Tested on Ryzen AI Max+ 395 (Strix Halo, 128 GB)** | About 1.05 s per second of speech, slightly slower than real time | Not tested | Community (free under US$500k) | Server, endpoints not documented |
| Drama 3 native HIP (Gufo, PR #839) | About 68 GB GPU memory in use | **Tested on Strix Halo** | First audio 610 ms, RTF 0.84 | Not stated | Community | `/v1/audio/speech` proposed |
| OpenAudio S1-mini | 0.5B | Not stated (PyTorch Fish Speech) | None published | Listed (13 languages) | CC-BY-NC-SA 4.0 | None |

So:
- **S2 Pro Q4 is the only Fish model small enough** to sit next to the planner on a normal Ryzen AI 300 laptop, and it speaks German. Its speed on an AMD iGPU through Vulkan is unmeasured. On a 16 GB NVIDIA card it only just keeps up with real time, so an iGPU may be slower.
- **Drama 3 only works on a Strix Halo machine** (Ryzen AI Max+ 395 with 64–128 GB), it is at best about real time, and its German is untested.

**Step 0 probe (timebox: 45 minutes):** on the demo machine, run S2 Pro Q4_K through audio.cpp (Vulkan) next to the loaded planner. Measure first audio and RTF for one English and one German sentence. Keep it if first audio is ≤ 600 ms and RTF ≤ 0.8. Otherwise use the defaults below. Handsfree would reach it through a separate speech-server URL in config, because Lemonade doesn't serve it.

### Recommendation

1. **Not Drama 3 on the demo machine** (unless it is a 128 GB Strix Halo). It doesn't claim German, has no AMD
   or ROCm path, isn't served by Lemonade, and at about 22 GB it would fight
   the planner (Gemma 4 26B) for the Ryzen PC's memory. Its only measured
   consumer result is on a 64 GB M4 Max.
2. **Not Fish's cloud API.** "Nothing leaves the box" is the pitch.
3. **English: keep `kokoro-v1`.** It's the fastest option, it runs on the CPU and keeps the NPU and iGPU free, and it's already wired in.
4. **German: `MOSS-TTS-Local` through Lemonade.** It uses the same `/v1/audio/speech` call, so it needs no new runtime and no new code path. Measure its first-audio time on the Ryzen PC in Step 0. If it's over about 600 ms, fall back to a community German Kokoro voice (e.g. "Martin").
5. **Fish S2 Pro Q4 as the "Fish voice", if the Step 0 probe passes.** It speaks German and fits next to the planner. Its research licence is fine for a hackathon demo, but it can't be the default in a shipped product without a commercial licence from Fish Audio.
6. **Drama 3 later, on a Mac:** a `mac-studio-voice` option using the MLX
   server, for English only, on 48 GB+ Macs. Not before the demo.

### Making German work across the stack

| Stage | Today | Change |
|---|---|---|
| Speech to text (`whisper-v3-turbo-FLM`) | Forced to English (`voice.language = "en"`) | Default to `auto`, and keep the detected language for the turn. If FLM's Whisper won't report it, detect from the transcript. |
| Grammar (fast path) | English phrases only | Add German phrasings for the demo commands ("Beleg ablegen", "ja", "nein", "stopp", "abbrechen", "Auto-Modus für diese Aufgabe") |
| Confirm and stop words | English only (`yes`, `cancel`, `stop`…) | Add `ja`, `bestätigen`, `nein`, `stopp`, `abbrechen` |
| Router (`d3-lite-FLM`) | English questions | Test it with German input in Step 0. If accuracy drops, translate the question text |
| Planner (Gemma 4) | Replies in English | System prompt: "reply in the user's language" |
| Speech out | Kokoro, English voice | Pick the voice by reply language: Kokoro for English, MOSS-TTS-Local for German |

### Latency budget (H5, grammar path, from end of speech)

| Stage | Budget |
|---|---|
| End of speech (releasing the key ends it, so no silence wait) | 0 ms |
| Speech to text on the NPU | ≤ 300 ms |
| Grammar plus kernel step | ≤ 20 ms |
| First audio: Kokoro (EN) / MOSS-TTS-Local (DE) | ≤ 150 ms / ≤ 600 ms |
| **Total** | **about 0.5 s EN / about 0.9 s DE** |

These numbers are targets. Step 0 replaces them with measured ones.

## 5. After the hackathon

In order, each with its exit test:

1. **Test bench:** grow the eval set from 83 to 200 English and German utterances (`handsfree eval` exists), latency probes, and CI (`cargo test`, `clippy -D warnings`, the Windows cross-check, and the grammar-only eval). Exit: S1 measured on both machines.
2. **Real runs on both operating systems:** every action for real on Windows and macOS. Exit: S3.
3. **Voice quality:** Silero VAD, Smart Turn with a silence fallback, and the planner reply streamed into speech. Exit: S2, and no more than 2 of 50 paused commands cut off.
4. **Breadth:** 40–60 actions per OS, chosen from eval misses. Before/after checks on accessibility writes. Exit: 25 multi-app tasks per OS by voice alone (S4).
5. **Safety:** a 30-case prompt-injection set that must pass 100%. (Raising the tier of arguments copied from screen, web or file text is already in.)
6. **The cut items:** always-on listening (two-stage wake word, echo cancellation), GAIA, packaging and signing. Exit: S5, and fewer than 1 false wake-up a day.

## 6. Bar for every change

- `cargo test`, `cargo clippy -D warnings` and the Windows cross-check pass.
- New kernel behaviour comes with a property test.
- The demo run (H1) still passes. Once the eval exists, its score must not drop.
- `handsfree audit --verify` passes after the run.

## 7. Risks

| Risk | What we do |
|---|---|
| The Ryzen PC isn't ready, or the models don't fit together | Step 0 comes first. The demo still works typed, so voice can slip |
| Lemonade or FastFlowLM breaking changes (weekly releases) | Pin Lemonade v2026.50.10 on the demo machine. Don't update during the event |
| German speech output is slow or sounds poor | Measure in Step 0. Fall back to a German Kokoro voice, or to English replies only |
| Kernel types change late | Freeze them in Step 1. Everything else blocks on that |
| Wi-Fi-off replay fails live | Rehearse it 3 times. Keep a recorded backup |

## 8. Decisions needed

1. **German speech out:** is MOSS-TTS-Local through Lemonade acceptable, or is Fish's voice specifically required (which would mean a CUDA machine or a Mac, not the Ryzen PC)?
2. **Owners:** who are P1–P4 today?
