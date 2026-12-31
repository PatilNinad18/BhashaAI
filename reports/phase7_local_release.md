# BhashaAI V1 · Local research release

V1 runs on one Windows machine. Translate is available by default. Simplify and Explain require both the startup switch and a fresh checkbox confirmation for each request. The semantic acceptance gate failed and 535 statistical audit decisions remain deferred. The release is for local research.

## Setup and operation

Run commands from the repository root. The CPU coordinator uses Python 3.13 with the `api` dependency group in `pyproject.toml`. The two model environments use Python 3.10 and PyTorch 2.9.1+cu126. The frontend uses Node.js 22 and the lockfile in `frontend`. For a fresh frontend checkout, run `npm ci` in that directory before starting. The installer may need dependency access. Serving the built application uses local assets.

| Component | Required local files |
| --- | --- |
| Translate | `.indic_venv`, Transformers 4.51.3, IndicTransToolkit 1.1.1, IndicTrans2-200M FP16 snapshot at the revision in [indictrans2.yaml](../configs/indictrans2.yaml) |
| Experimental B | `.aiml_venv`, Transformers 5.20.2, PEFT 0.18.0, Qwen3-1.7B NF4 with BF16 compute at the revision in [model.yaml](../configs/model.yaml) |
| Adapter | `BHAASHAAI_ADAPTER_DIR`, selected step 300, SHA-256 `cb71ce9e87484f974a667ea9c400ef417fec1a1703ef4189ca85443a798236cf` |

Set `BHAASHAAI_MODEL_CACHE` to the local cache root. The worker checks the pinned files, runtime, code and model settings against [the frozen selection](../configs/phase5_final_selection.json). The app has no dataset dependency at runtime. Close competing GPU sessions before using it.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_local.ps1
```

Keep the terminal open. Visit [Workspace](http://127.0.0.1:5173/) and [API documentation](http://127.0.0.1:8000/docs). Add `-EnableExperimental` to enable the two experimental routes. The unified launcher explicitly sets the experimental flag for each launch, overriding inherited settings. If either default port is occupied, specify `-FrontendPort 5174 -ApiPort 8001`. The launcher configures the corresponding API address and exact loopback CORS origin. Use `-SkipBuild` only with an up-to-date build for the default API port.

In a second terminal, run the following command. The launcher closes its own preview through the input pipe when the API stops. The API cancels running jobs, reaps its worker and clears the in-memory job records.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\stop_local.ps1
```

## Architecture

```mermaid
flowchart LR
    Browser[React workspace] -->|Local HTTP| API[FastAPI CPU coordinator]
    API --> Queue[Bounded in-memory queue]
    Queue --> Dispatcher[Single dispatcher]
    Dispatcher -->|Correlated JSON lines| Indic[IndicTrans2 worker]
    Indic --> Translation[Hindi translation]
    Translation -->|Translate| API
    Translation -->|Explicit opt-in| Exit[Unload and reap IndicTrans2]
    Exit --> Qwen[Qwen step-300 worker]
    Qwen -->|Transformation and original translation| API
    Indic --> Lock[Exclusive GPU lock]
    Qwen --> Lock
```

```mermaid
stateDiagram-v2
    [*] --> Queued
    Queued --> Running
    Queued --> Cancelled
    Running --> Completed
    Running --> Failed
    Running --> Cancelled
    Completed --> Expired
    Failed --> Expired
    Cancelled --> Expired
```

One worker can stay resident for 120 idle seconds. A switch waits for process exit before starting the next engine. Cancellation and timeout terminate the active worker before resolving the job. The API retains intermediate translation when a transformation fails. Logs contain job IDs, timings and fixed codes. Text remains in memory unless the user chooses to copy or download it. See [API contracts](phase6a_api.md) and [stage timing definitions](phase6b1_latency.md).

## GPU evidence and performance

The developer confirmed all three API modes on the RTX 4050 Laptop GPU and reported successful IndicTrans2 cancellation followed by recovery. Qwen cancellation is pending. The original short translation took over 114 seconds. There is no saved per-job trace for that request, the cancellation or a matched cold/warm API comparison. The following measurements come from the saved Phase 5B evaluation on the same GPU.

| Route | Generation median / P95 | Median tokens/s | Peak allocated / reserved |
| --- | ---: | ---: | ---: |
| IndicTrans2 Translate | 4.50 / 8.82 s | 5.552 | 0.455 / 0.484 GiB |
| Simplify B, Qwen stage | 81.93 / 182.58 s | 1.104 | 1.442 / 2.289 GiB |
| Explain B, Qwen stage | 97.68 / 186.80 s | 1.119 | 1.442 / 2.289 GiB |

The Qwen runs used cached translations. These stage figures exclude model loading and handoff. The Phase 6B.1 CPU checks measured 3.7547 seconds for IndicTrans2 full verification and 11.9825 seconds for Qwen. The subsequent metadata checks took 0.009622 and 0.010121 seconds respectively. [Performance methodology and manual device procedure](phase6b1_latency.md)

## Final evaluation

The saved Phase 5B evaluation verified 2,617 predictions. The metrics measure reference overlap. Across the five evaluations, 78 outputs reached the token limit. The strict development gate recorded three new critical regressions in Configuration B. Examples include changed payment obligations, conditions and instructions. The original Hindi translation remains accessible for comparison with an experimental result.

| Evaluation | Cases | BLEU | chrF++ |
| --- | ---: | ---: | ---: |
| Custom Translate | 30 | 24.8360 | 51.2181 |
| Custom Simplify | 30 | 8.4395 | 35.4135 |
| Custom Explain | 30 | 5.4394 | 30.8213 |
| IN22-Gen | 1,024 | 30.3810 | 55.4952 |
| IN22-Conv | 1,503 | 15.9509 | 47.1391 |

## Idle exit investigation

Idle expiry closes the worker's stdin. The child closes the model context and releases the GPU lease. If the process remains alive after `BHAASHAAI_WORKER_STOP_SECONDS` (default 5), the parent kills it. The previous `reason=idle` log could describe either outcome. The new log adds `termination`, `grace_s`, `unload_s` and the exit code. A CPU subprocess exceeding the deadline reproduced a nonzero exit with `termination=grace_timeout`. Another child returned exit code 7 after EOF, recorded as `termination=eof`. Both cases emitted warnings. Explicit cancellation uses `termination=forced`. The original GPU idle incident lacks the termination record required to identify its cause.

## Git audit

The Phase 7 audit found 57 tracked paths matching the original exclusions. Phase 7.1 reviewed these paths, retained the aggregate development chart and removed the private files from the index. The original Git history still contains them. See the [publication audit](phase7_1_publication.md) before sharing a source snapshot.

## Local release checklist

The Windows launch checks used ports 5174 and 8001 because the default ports were occupied. The API returned `status=ok`, zero queued and running jobs, `gpu_probe_performed=false` and `research_only=true`. The browser showed both experimental modes disabled on default startup. With the explicit switch, selecting Simplify displayed an unchecked consent box and a disabled Generate button. Both shutdowns completed and neither alternate port remained listening. No inference job was submitted during these checks.

The browser initially showed horizontal overflow at 320 pixels. Removing the body minimum width let the page fit the 305 pixels available after the vertical scrollbar. The final checks measured document widths against available widths on all three routes at 320, 390, 768 and 1366 pixels. All 12 checks passed. The browser also confirmed focus moved to the main content after navigation and Tab reached the mode controls. Both themes were inspected.

- [x] Frozen model routing, experimental consent, research restrictions and evaluation figures documented.
- [x] CPU regression checks passed in the API (30), Qwen environment (126) and IndicTrans2 environment (126). All 20 frontend tests, TypeScript, ESLint and the production build passed.
- [x] Responsive layout and keyboard focus verified in the browser across the three pages.
- [x] Keyboard skip link, navigation focus, accessible score headers, input validation and status announcements checked in automated tests.
- [x] Local startup and shutdown tested with alternate ports. Both services bound to loopback and the shutdown script released them.
- [x] Developer-reported IndicTrans2 cancellation and recovery recorded separately from Qwen.
- [ ] Confirm a running Qwen cancellation during the Qwen generation stage. Verify the retained translation, worker exit, GPU release and next successful translation.
- [ ] Capture a fresh idle exit line and observe GPU memory release. Compare cold and warm API timings using the [manual procedure](phase6b1_latency.md).
- [ ] Check 200% browser zoom and reduced motion on the target device. Use a screen reader with Hindi speech enabled to verify pronunciation, status announcements and result navigation.
