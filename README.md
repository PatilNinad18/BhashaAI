# BhashaAI · English to Hindi

**Local research release · V1**

An English notice can be difficult to act on even after translation. BhashaAI lets a reader compare a Hindi translation with a shorter version or an explanation of the required action. Keeping the original English and the intermediate translation visible helps readers check whether a deadline, condition or permission survived the transformation.

**Research status** — The semantic acceptance gate failed. The full statistical audit has 535 deferred decisions. Simplify and Explain are experimental and disabled by default. Check important information against the source.

[Setup](#run-locally) · [Architecture](#architecture) · [Evaluation](#evaluation) · [API](#api) · [Model card](MODEL_CARD.md) · [Dataset documentation](DATASET_CARD.md)

## Features

- **Translate** uses IndicTrans2-200M for English-to-Hindi translation.
- **Simplify** aims for shorter sentences and familiar Hindi. **Explain** aims to clarify actions and conditions. Both require server enablement and per-request consent.
- **Workspace** supports keyboard navigation, copy and UTF-8 download, cancellation, progress and stage timings. **Research** shows evaluation results. **Settings** shows available modes and model identities.
- **Local execution** uses offline model snapshots. Text stays in memory during the session. Logs contain job IDs, timings, token counts and fixed error codes.

## Screenshots

### Workspace

![Empty Workspace with English input, Hindi output and Translate selected](docs/images/workspace.png)

### Research

![Research page showing held-out scores, model routing, training details and semantic limitations](docs/images/research.png)

## Development comparison

The development comparison below shows the measured validation results for 40 Simplify and 30 Explain examples. B timing covers the Qwen stage after a cached translation.

![Matched development comparison of direct Qwen, hybrid B and IndicTrans2](reports/phase5_expanded_comparison.png)

## Architecture

```mermaid
flowchart LR
    UI[React workspace] -->|Submit and poll| API[FastAPI coordinator]
    API --> Q[Bounded job queue]
    Q --> I[IndicTrans2 FP16]
    I --> T[Hindi translation]
    T -->|Translate| API
    T -->|Experimental consent| R[Release IndicTrans2]
    R --> B[Qwen NF4 and step-300 adapter]
    B -->|Transformation and translation| API
    I --> L[Exclusive GPU lock]
    B --> L
```

The CPU coordinator runs one job at a time. Separate Python processes isolate incompatible Transformers versions. A worker verifies the frozen model files before loading the weights. Consecutive translations reuse the resident worker for up to 120 idle seconds. Switching engines waits for the previous process to exit. A failed transformation can still return the intermediate translation.

**Stack** · Python, FastAPI, Pydantic, Uvicorn, PyTorch, Transformers, IndicTransToolkit, PEFT, bitsandbytes, React, TypeScript, Vite, Zustand, Tailwind CSS and Vitest.

## Run locally

The reference system used Windows, an RTX 4050 Laptop GPU with 6 GiB VRAM, CUDA 12.6, Python 3.13 for the API, Python 3.10.0 for each model worker and Node.js 22. The project needs local model files. The repository contains no weights, adapter or datasets. Translate can run with the IndicTrans2 snapshot alone.

### 1. Prepare the environments

Run from the repository root in PowerShell. Use the Windows Python launcher for 3.13. Set `BHAASHAAI_WORKER_PYTHON` in your PowerShell session to the full path of your 64-bit Python 3.10.0 executable. The workers check the exact patch version. Install the Visual Studio C++ build tools and Windows SDK for the IndicTransToolkit source build, or provide a compatible wheel. The CUDA wheel is about 2.6 GB. The install commands require access to the package sources or equivalent local wheels.

```powershell
py -3.13 -m venv .api_venv
.\.api_venv\Scripts\python.exe -m pip install -e ".[api]"
$env:BHAASHAAI_API_PYTHON = (Resolve-Path .\.api_venv\Scripts\python.exe).Path

$workerPython = $env:BHAASHAAI_WORKER_PYTHON
& $workerPython -V
& $workerPython -m venv .indic_venv
.\.indic_venv\Scripts\python.exe -m pip install torch==2.9.1+cu126 --index-url https://download.pytorch.org/whl/cu126
.\.indic_venv\Scripts\python.exe -m pip install -r requirements/indic.txt

# Optional for experimental modes
& $workerPython -m venv .aiml_venv
.\.aiml_venv\Scripts\python.exe -m pip install torch==2.9.1+cu126 --index-url https://download.pytorch.org/whl/cu126
.\.aiml_venv\Scripts\python.exe -m pip install -r requirements/qwen.txt

npm.cmd --prefix frontend ci
```

The API and frontend checks run without model files.

```powershell
.\.api_venv\Scripts\python.exe -m pip check
.\.api_venv\Scripts\python.exe -m unittest discover -s tests/api
npm.cmd --prefix frontend test
npm.cmd --prefix frontend run typecheck
npm.cmd --prefix frontend run lint
npm.cmd --prefix frontend run build
```

### 2. Configure local files

Request access to the gated IndicTrans2 model on Hugging Face before downloading its snapshot. Place the exact snapshots under `.cache/models/hub/models--<organization>--<model>/snapshots/<revision>`. The workers verify the files listed under `snapshot_sha256` in the frozen selection. Experimental modes require the verified adapter export in `checkpoints/final-adapter`.

For custom locations, copy [the template](.env.example) to `.env` and set `BHAASHAAI_MODEL_CACHE` to the directory containing `hub`, `BHAASHAAI_ADAPTER_DIR` to the adapter export directory or `BHAASHAAI_TEMP_DIR` to the worker scratch directory. Relative paths start at the project root. Process variables take precedence.

The research scripts use `data/` for datasets and evaluation outputs and `checkpoints/` for training runs. Set `BHAASHAAI_DATA_ROOT` and `BHAASHAAI_CHECKPOINT_ROOT` in the process environment to relocate those directories. Reproducing the original evaluation requires the separately retained research inputs and frozen plan.

| Artifact | Required revision |
| --- | --- |
| [IndicTrans2-200M](https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M) | `2cfd0a20057756d756bf3e53528f492afc52f91a` |
| [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| BhashaAI adapter | Step 300, exact files and hashes in the [frozen selection](configs/phase5_final_selection.json) |

### 3. Start and stop

In the launch terminal, set the API interpreter again if you opened a new PowerShell session.

```powershell
$env:BHAASHAAI_API_PYTHON = (Resolve-Path .\.api_venv\Scripts\python.exe).Path
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_local.ps1
```

Open [the workspace](http://127.0.0.1:5173/). Add `-EnableExperimental` to the launch command only when the verified adapter is available. For occupied ports, append `-FrontendPort 5174 -ApiPort 8001` and open [the alternate workspace](http://127.0.0.1:5174/). Keep the terminal open. Stop from a second terminal at the repository root.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\stop_local.ps1
```

## API

The [local Swagger UI](http://127.0.0.1:8000/docs) documents the eight endpoints. The [API guide](reports/phase6a_api.md) covers errors, limits and job states. The following example uses the default ports.

```powershell
$api = 'http://127.0.0.1:8000/api/v1'
Invoke-RestMethod "$api/capabilities"
$body = @{ source_en = 'Please keep the receipt.' } | ConvertTo-Json
$job = Invoke-RestMethod -Method Post -Uri "$api/translate" -Body $body -ContentType 'application/json'
while ($job.state -in 'queued','running') {
    Start-Sleep -Seconds 2
    $job = Invoke-RestMethod "$api/jobs/$($job.job_id)"
}
$job.stages
if ($job.state -eq 'completed') { $job.translation.text } else { $job.error }
```

For Simplify or Explain, use the corresponding endpoint and include `experimental_opt_in = $true` in the request body. To cancel, send `POST /api/v1/jobs/{job_id}/cancel`.

## Dataset and QLoRA

The local research set contains 2,500 training examples, 250 validation references and 90 held-out references. The pipeline screened for sensitive content, checked duplicates and source-family overlap, and isolated IN22 for final evaluation. The training set includes 256 human-verified and 2,244 AI-reviewed examples. All 340 custom references received human verification. [Dataset card](DATASET_CARD.md)

Qwen3-1.7B was fine-tuned with 4-bit NF4, BF16 compute, rank-16 LoRA and assistant-only loss masking. Two epochs took 626 optimizer steps. The selected step-300 adapter has 17,432,576 trainable parameters. Teacher-forced validation loss fell from 1.33312 to 0.61626, a 53.77% reduction. [Model card](MODEL_CARD.md)

## Evaluation

The saved evaluation verified 2,617 predictions. BLEU and chrF++ measure reference overlap. The scores and the validation loss reduction do not measure accuracy. The three custom tasks use different references.

| Evaluation | Cases | BLEU | chrF++ |
| --- | ---: | ---: | ---: |
| Custom Translate · IndicTrans2 | 30 | 24.8360 | 51.2181 |
| Custom Simplify · B | 30 | 8.4395 | 35.4135 |
| Custom Explain · B | 30 | 5.4394 | 30.8213 |
| IN22-Gen · IndicTrans2 | 1,024 | 30.3810 | 55.4952 |
| IN22-Conv · IndicTrans2 | 1,503 | 15.9509 | 47.1391 |

### Observed latency

The original backend had a short translation taking **over 114 seconds**. That observation predates worker reuse and lacks a stage trace. The table gives measured warm request times from the custom evaluation on the RTX 4050. The B rows use cached translations and cover only the Qwen stage.

| Route | Warm median | Warm P95 | Median output tokens/s |
| --- | ---: | ---: | ---: |
| IndicTrans2 | 4.53 s | 8.87 s | 5.552 |
| Simplify · Qwen | 82.07 s | 182.80 s | 1.104 |
| Explain · Qwen | 97.83 s | 186.94 s | 1.119 |

Cold CPU verification took 3.75 seconds for IndicTrans2 and 11.98 seconds for Qwen. Follow-up metadata checks took about 10 ms. Matched cold and warm API timings remain pending. These observations depend on the hardware, workload and worker state. [Final evaluation summary](reports/phase7_local_release.md#final-evaluation) · [Timing definitions and manual procedure](reports/phase6b1_latency.md)

## Limitations

The experimental pipeline introduced three new critical regressions in development. Errors included changed payment obligations and unsupported conditions. Translation can also misread contextual wording. Across the final evaluations, 78 outputs reached the token limit. Automated warnings can miss factual errors. The local release retains the failed semantic gate and 535 deferred audit decisions.

## License

The original BhashaAI code is available under the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for bundled assets and upstream model and dataset terms.

[Local release checklist](reports/phase7_local_release.md) · [Publication readiness](reports/phase7_1_publication.md)
