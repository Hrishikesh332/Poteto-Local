# Poteto Local

**The local operator you can trust.** Hold the talk key. Speak. Release. It does what you asked and talks back while it works. No wake word, no window, no cloud.

Built at LOCAL HACK, Copernicus Berlin x AMD.

```mermaid
flowchart TB
    subgraph SURFACE["Voice and surface"]
        TK["Talk key: hold Right Alt or Option, speak, release"]
        STT["Speech to text"]
        TTS["Speech out"]
        GLOW["Status glow"]
    end

    subgraph KERNEL["Control kernel: pure, no IO"]
        STEP["step(state, event)"]
        GATE["Policy gate: risk tiers T0 to T3"]
        DIG["Approval digest"]
        CHAIN["Hash-chained transcript"]
        REPLAY["Verify chain, re-execute offline"]
    end

    subgraph CASCADE["Cost cascade"]
        SHORT["1. Exact shortcuts"]
        GRAM["2. Deterministic grammar"]
        EMB["3. Embedding match"]
        ROUTE["4. Router model"]
        PLAN["5. Planner: computer-use specialist"]
    end

    subgraph HANDS["Hands"]
        CDP["Browser CDP"]
        SH["PowerShell allowlist"]
        AX["Native accessibility"]
    end

    subgraph HARDWARE["One machine, Lemonade server"]
        NPU["NPU: STT, embeddings, router"]
        IGPU["iGPU: planner GGUF"]
        CPU["CPU: speech out"]
    end

    TK --> STT --> SHORT
    SHORT --> GRAM --> EMB --> ROUTE --> PLAN
    PLAN -->|structured proposal| STEP
    GRAM -->|matched action| STEP
    STEP --> GATE
    GATE -->|T2 or T3: speak readback, wait| SURFACE
    GATE -->|approved effect| HANDS
    HANDS -->|result event| STEP
    STEP --> DIG --> CHAIN
    CHAIN --> REPLAY
    STT -.runs on.-> NPU
    EMB -.runs on.-> NPU
    ROUTE -.runs on.-> NPU
    PLAN -.runs on.-> IGPU
    TTS -.runs on.-> CPU
```

## Why trust it

Every computer-use agent asks you to trust it. This one shows its work.

- **The kernel is pure.** `step(state, event) -> (state, effects)` does no I/O and reads no clock. Same kernel, same events, same effects, same hash. Replay is a property of the math, not a demo trick.
- **Consent binds exactly.** Approval carries a digest of the exact resolved action. Change one argument and the old approval no longer matches. The spoken sentence, the digest, and the executed action are one object.
- **Tiers come from the target, not the tool.** Typing into "Amount" is T1. Clicking "Submit" is T2. Payment and credential labels land in the strongest tier, and host policy can refuse them outright. A mishearing cannot raise the boundary.
- **Injected text is not your voice.** Arguments containing text read from a screen, page, file, or clipboard are raised a tier. A web page cannot talk the agent into something you would not.
- **Everything is logged.** Every action, approval, and refusal lands in a hash-chained transcript. Wi-Fi off, the session replays and the artifacts verify.

## The boundary

| Tier | Meaning | What happens |
|---|---|---|
| T0 | Read-only | Runs silently |
| T1 | Reversible | Runs, then is announced |
| T2 | Hard to reverse | Spoken readback, then Enter or click |
| T3 | Irreversible | Always needs a key press or click, never voice alone |

Auto mode exists for long tasks: ask for it, confirm it a second time explicitly, and it expires in 15 minutes at the latest. It never covers T3. "Stop", Esc, or the stop button halts everything and leaves auto mode at once.

## The product arc

Today: the control plane plus its first application, computer use. That is the layer everything else stands on.

1. **Home control.** The same kernel mediating lights, electronics, robot cleaners. The boundary that protects your desktop protects your house.
2. **Edge camera intelligence.** Local camera streams with on-device detection. Motion, the doorbell moment, the pet cam.
3. **The baby cam.** The camera pointed at your child is the last stream you want leaving the house. Cloud assistants cannot make that promise. A control plane on local hardware can, and the transcript proves it.

## Status

Early build. What exists today:

| Piece | State |
|---|---|
| Control kernel (`crates/kernel`) | Built. Consent contract tests passing |
| Lemonade client (`crates/lemonade`) | Built |
| Desktop hands (`crates/hands`) | Built. Tiered tool catalog, macOS and MCP hosts |
| Home robot sim (`crates/robot`) | Built. Smart-home devices in physics simulation, as tools |
| Browser CDP hands | Lane open |
| Voice loop | Lane open |
| Expense-form demo | Lane open |

The workspace passes 74 tests, 0 failures.

## Develop

```bash
cd handsfree
cargo test
```

Rust 1.90 or later. The kernel is pure and platform-free; the hands target Windows first, macOS for development.

## License

Apache-2.0
