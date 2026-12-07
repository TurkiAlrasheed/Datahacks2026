# RoboRanger — Project Summary

RoboRanger is a portable, hardware-based eco tour guide built for DataHacks 2026. Point it at anything in nature and it tells you what it's looking at — in the voice of a national park ranger — and answers follow-up questions about the animal or plant. The demo target is **La Jolla Cove**, but the system is designed to work anywhere.

Target hardware: **Arduino UNO Q** (Linux Debian, quad-core SoC, Python 3.11).

Devpost: https://devpost.com/software/roboranger

---

## Two Architectures, One Product

RoboRanger was built in two distinct phases that reflect how the project's constraints evolved.

### Architecture 1 — Network Agent

The first architecture offloaded all intelligence to the cloud. A lightweight Arduino client captured camera frames and microphone audio, sent them over HTTP to a FastAPI server, and played back the TTS audio it received. The server ran the species classifier (DINOv2 ViT-B/14) and the ranger agent (Claude Haiku via the Anthropic API), with ElevenLabs handling both transcription and text-to-speech.

This got a working demo quickly and produced high-quality narration, but it required an internet connection, an ngrok tunnel, and API keys at runtime for ElevenLabs TTS and STT.

→ See [networkAgentREADME.md](networkAgentREADME.md) for full details on this architecture.

### Architecture 2 — On-Device Agent

The second architecture moved everything onto the device. No cloud, no API keys, no connectivity required after setup. The tradeoffs were significant — a 360M-parameter local LLM instead of Claude Haiku, whisper.cpp instead of ElevenLabs Scribe, Piper instead of ElevenLabs TTS — and the engineering challenge was making those tradeoffs feel invisible to a visitor asking natural questions.

→ See [onDeviceAgentREADME.md](onDeviceAgentREADME.md) for full details on this architecture, including build workflow, device setup, and how to run it.

---

## What the On-Device Agent Does

The final system runs entirely on the UNO Q. A visitor points the device at an animal or plant. It identifies what it sees, announces it, then takes spoken questions and answers them — all locally, in a few seconds per turn.

```
Camera (one frame at startup)
    └─→ MobileNetV3-L TFLite     ─→  species_id
                                           │
Microphone (push-to-talk per question)     │
    └─→ Whisper.cpp (ggml-tiny.en)         │
              │                            │
              ▼                            ▼
         query text    ──→    RoboRangerPipeline
                                    │
              ┌─────────────────────┤
              │                     │
         Direct route         RAG + LLM
         (blurb fields,       (sqlite-vec retrieval +
          sub-ms, no LLM)      SmolLM2-360M via llama.cpp)
              │                     │
              └─────────────────────┘
                          │
                    Piper TTS → aplay
```

The entry point is `full_roboranger_run.py`. Species identification happens **once at startup** — the camera is opened, one frame is classified, the result is announced, and the camera is released. All subsequent turns are voice-only. This keeps per-turn latency predictable and avoids holding the camera handle in the voice loop.

---

## Key Engineering Decisions

### Why move off the cloud at all?

The network agent worked, but connectivity is unreliable at a park. The demo also felt more compelling — and the science more honest — when the device genuinely operated on its own. A ranger in the field doesn't need a cell signal to know what a sea lion eats.

### Vision: MobileNetV3 over DINOv2

DINOv2 ViT-B/14 was the right backbone for training accuracy but too large to run at any useful rate on the UNO Q. MobileNetV3-Large at 320×320 is small enough for one-shot identification with TTA (4 views). The accuracy gap was closed with two training techniques:

- **Two-phase training**: freeze the backbone and train only the classification head first, then unfreeze the top blocks and fine-tune at a lower rate. With ~20 images per class, training the head before unfreezing prevents the backbone from being destroyed before the head stabilizes.
- **Temperature scaling**: a scalar `T` is fitted so the softmax outputs are calibrated probabilities rather than raw overconfident scores. It is fit on the *exported* model's TTA-averaged validation output — the same distribution the identification threshold is applied to on the device.

**Test-Time Augmentation** (4 views per frame: original, horizontal flip, 90% crop, 80% crop) improves top-1 accuracy at no extra model cost — just 4× the interpreter invocations per classification.

**Quantization matters more than preprocessing.** Full-integer post-training quantization collapses MobileNetV3-Large: on the device path its top-1 fell to ~17–23% while the float model scores ~79%. int8 activations get one scale per tensor, and in many of this model's tensors the channels differ 6× to over 30× in range, so the small channels are left with one or two int8 levels. The worst case is the ImageNet-pretrained stem. Neither hard-swish nor squeeze-excite is the cause as such, and no calibration set fixed it, including calibrating on the test split itself. The shipped model uses dynamic-range quantization (int8 weights, float activations): 79.5% top-1 with TTA on the held-out test split, agreeing with the float model on 94% of images, at about the same file size (3.4 MB). Its identification threshold (0.63) is fit for ≥ 90% precision, and on test it announced a species for 0% of seashore frames. Every exported model carries a `model_manifest.json` declaring its input preprocessing, class order, temperature and threshold, and the runtime refuses a model whose tensors disagree with it.

### Knowledge: offline RAG instead of bigger weights

Fitting La Jolla Cove species knowledge into a 360M-parameter model's weights would require fine-tuning and would still produce hallucinations on edge cases. Instead, a `corpus.db` SQLite database is built on the laptop and shipped to the device. It holds:

- **Structured blurbs** — typed JSON records per species (appearance, diet, habitat, behavior, danger to humans/pets, notable facts), generated from Wikipedia source text by a local Ollama model. Danger fields are enums (`"no"` / `"mild"` / `"yes"`), not free text, because small models are far more reliable on labeled values than on interpreting hedged prose.
- **Wikipedia text chunks** — full paragraphs embedded with `bge-small-en-v1.5` and stored in a `sqlite-vec` table **partitioned by species**. The device always knows the species before it searches, so retrieval is an exact nearest-neighbor search over just that species' chunks. The earlier global index took the 50 nearest chunks across *all* species and filtered afterwards: 20% of questions lost a better snippet even with the species name added to the query, and 52% of questions phrased without the name got no snippets at all. The partitioned search misses none and is ~11× faster.

For the majority of visitor questions ("what does it eat?", "is it dangerous?"), the answer comes entirely from the structured blurb — no retrieval, no LLM. Only complex or open-ended questions go to SmolLM2.

### Query routing: four stages before the LLM

The pipeline is designed so the LLM is the last resort, not the first. Four stages run before any generation:

1. **WildlifeGate** — rejects off-topic questions (bathrooms, parking, chitchat) using a relative comparison between two embedding centroids. Any positive margin toward the wildlife centroid → accept. A relative comparison is essential because off-topic queries like "where is the X" score high against wildlife intents in absolute terms; they only look off-topic when directly compared to an off-topic centroid.

2. **BlurbStore** — SQLite lookup. If the species isn't in the corpus, the pipeline refuses cleanly. This is better than letting the LLM hallucinate from zero grounding.

3. **IntentClassifier** — 8-way classification (DESCRIPTION, DANGER, DIET, HABITAT, SIZE, BEHAVIOR, IDENTIFICATION, CONSERVATION) using the same `bge-small` embedder with per-intent prototype centroids. No second model load.

4. **Direct route** — for high-confidence simple intents, the answer is formatted from blurb fields in code and returned without retrieval or LLM. Sub-millisecond. This is where "is it dangerous?" and "what does it eat?" are handled for the vast majority of turns.

### Prompt engineering for a 360M model

SmolLM2-360M follows short, declarative instructions well but struggles with implicit reasoning tasks. Two specific interventions were needed:

**Danger polarity**: visitors phrase risk questions in opposite ways ("is it dangerous?" vs. "is it safe to touch?"). The model cannot reliably flip "yes"/"no" based on question framing. The prompt builder detects the question's polarity and rephrases both the verdict prose and the directive lead word to match — so the model only needs to paraphrase the provided text, not reason about the flip.

**Verdict blocks**: for DANGER intent, the danger fields are rendered as a plain-English `VERDICT:` sentence at the top of the species facts block, set off by blank lines. Small models track section breaks better than inline modifiers, and leading with the verdict means the answer is correct even if the model truncates early.

### Latency: hiding load time

The UNO Q is slow to load models, and the only stretch of a session where the visitor is busy is the few seconds they spend aiming the camera. Startup is built around that window:

- **Piper loads first**, before anything else, so the device can speak error messages during the rest of startup rather than going silent.
- **Whisper and the entire Q&A pipeline load on background threads** while the camera is capturing and classifying: the embedder (whose torch import costs more than the model itself), the gate and intent centroids, and the LLM's weights, which are pulled in by a 1-token request carrying the real system prompt. On the laptop that is 17.6 s of loading the visitor never waits through, and the device is slower still. Only the corpus connection is left for the main thread — sqlite3 connections are bound to the thread that creates them — and that step takes 4 ms.
- **The first real prompt is prefilled while the device is talking.** Once the species is known, retrieval and prompt assembly run (40 ms) and the prompt goes to llama.cpp with `max_tokens=1` on its own thread, so prompt processing overlaps the spoken "I see a …" instead of following it. `--cache-prompt` then reuses that prefix for the visitor's first real question; the blurb field order depends on the question's intent, so the rest of the prompt is re-encoded when the intent changes.

---

## What Was Used (On-Device)

| Component | Technology |
|---|---|
| Vision classifier | MobileNetV3-Large 320px (TF/Keras), dynamic-range quantized TFLite via the Keras converter, run with LiteRT |
| Species knowledge | SQLite + sqlite-vec (species partition key), bge-small-en-v1.5 embeddings |
| LLM | SmolLM2-360M-Instruct (q8_0 GGUF), served via llama.cpp |
| STT | whisper.cpp (ggml-tiny.en-q5_1.bin) via pywhispercpp |
| TTS | Piper TTS (en_US-lessac-low.onnx) |
| Blurb generation | Ollama (laptop-side build step, not on device) |

## What Was Used (Network Agent)

| Component | Technology |
|---|---|
| Vision classifier | DINOv2 ViT-B/14, fine-tuned on iNaturalist La Jolla data |
| Ranger agent | Claude Haiku (`claude-haiku-4-5-20251001`) via Anthropic API |
| STT | ElevenLabs Scribe (`scribe_v1`) |
| TTS | ElevenLabs (`eleven_turbo_v2_5`, voice "Brian") |
| Server | FastAPI + uvicorn, tunneled via ngrok |
