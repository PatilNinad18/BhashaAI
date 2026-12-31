# Phase 6A local API contract and manual execution

The API is a local research service. Translate is enabled by default. Simplify and Explain require both explicit server enablement and a per-request opt-in. The strict Phase 5 semantic gate remains failed, and 535 statistical audit decisions are deferred.

## Start and stop on Windows

Close any active BhashaAI GPU notebook sessions first. The CPU coordinator uses the existing Python 3.13 installation with FastAPI 0.116.1, Uvicorn 0.35.0, Pydantic 2.10.6 and HTTPX 0.28.1. The coordinator does not import the model stacks. The workers continue to use the exact `.indic_venv` and `.aiml_venv` Python 3.10 environments.

In a PowerShell terminal:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_backend.ps1
```

Open `http://127.0.0.1:8000/docs` for offline Swagger UI. The OpenAPI schema is at `http://127.0.0.1:8000/openapi.json`. The static Swagger UI code and styles are vendored locally, and the online schema validator is disabled.

Press Ctrl+C in the startup terminal, or invoke the shutdown script from a separate terminal:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\stop_backend.ps1
```

Shutdown closes intake, cancels queued and running jobs, waits for the active worker to exit, and clears transient text/results. The script sends a local file-based shutdown signal and never terminates an unrelated process. If the launcher was forcibly stopped, use the shutdown script to clean a stale control file once its recorded process has exited.

### Configuration

Copy `.env.example` to the project root as `.env` if different defaults are needed. The application factory and managed launcher read that file independently of the current working directory. Explicit process environment variables take precedence over file values, and the startup switches below override the flag for that launch. Windows UTF-8 BOM and UTF-16 dotenv files are supported. Boolean values are case-insensitive and surrounding whitespace is ignored. Accepted values are `true`, `false`, `1`, and `0`.

The `.env` file is ignored by Git. Configuration is captured when the application starts. Editing the file or changing PowerShell variables after startup does not alter an existing server. Stop the old server and wait for successful shutdown before starting a new one. The startup terminal prints `Experimental modes: enabled` or `Experimental modes: disabled` and the capabilities endpoint reports the effective route availability.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\stop_backend.ps1
# After the previous server has stopped:
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_backend.ps1 -EnableExperimental
```

Use `-DisableExperimental` to force the server-side flag off for a launch, including when the local `.env` enables it. If shutdown reports a listener without a managed control record, close that server's terminal and wait for its port to be released. The shutdown script returns a nonzero exit code when shutdown is still pending and avoids forcibly killing an unidentified process.

| Environment variable | Default | Meaning |
|---|---|---|
| `BHAASHAAI_API_HOST` | `127.0.0.1` | Loopback binding, also accepts `localhost` |
| `BHAASHAAI_API_PORT` | `8000` | Local HTTP port |
| `BHAASHAAI_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated exact local origins |
| `BHAASHAAI_ENABLE_EXPERIMENTAL` | `false` | Server-side Simplify/Explain opt-in |
| `BHAASHAAI_QUEUE_CAPACITY` | `8` | Maximum queued jobs excluding the single active job |
| `BHAASHAAI_RETAINED_JOBS` | `128` | Maximum transient job records |
| `BHAASHAAI_RETENTION_SECONDS` | `1800` | Terminal result retention, swept periodically and on access |
| `BHAASHAAI_JOB_TIMEOUT_SECONDS` | `1800` | Execution deadline from job start, including cold loading and both experimental stages |
| `BHAASHAAI_WORKER_STOP_SECONDS` | `5` | Grace interval for terminating a worker before forceful reaping |
| `BHAASHAAI_WORKER_IDLE_SECONDS` | `120` | Resident worker lifetime after a successful stage. Zero unloads immediately. |

The startup script accepts an optional `BHAASHAAI_API_PYTHON` process environment variable pointing to an API-only Python executable. Use this if a dedicated CPU API environment is desired. The `api` optional dependency group in `pyproject.toml` specifies the API packages. Neither model environment needs API dependencies.

## HTTP endpoints

| Method and path | Result |
|---|---|
| `GET /api/v1/health` | Coordinator status, queued/running counts, health probe does not initialize CUDA |
| `GET /api/v1/capabilities` | Language pair, input/output limits, enabled routes, opt-in requirements and research restrictions |
| `GET /api/v1/models` | Frozen engine identities, model revisions, precisions, adapter step/hash, prompt and decoder settings |
| `POST /api/v1/translate` | `202 Accepted` with queued job |
| `POST /api/v1/simplify` | `202 Accepted` when both experimental opt-ins are present |
| `POST /api/v1/explain` | `202 Accepted` when both experimental opt-ins are present |
| `GET /api/v1/jobs/{job_id}` | Current job state and available stage results |
| `POST /api/v1/jobs/{job_id}/cancel` | Cancels queued work immediately, waits for a running worker to exit, returns terminal jobs unchanged |

### Request body

```json
{
  "source_en": "The community library opens at 9 a.m. on Monday.",
  "source_language": "en",
  "target_language": "hi",
  "experimental_opt_in": false
}
```

`source_en` is required, and the other fields have the displayed defaults. Only the explicit `en` to `hi` language pair is supported. Empty/whitespace-only strings, invalid Unicode, unsupported control characters, extra fields, wrong field types, and inputs over 6,000 characters are rejected synchronously. The declared source language is validated through the API contract; there is no automatic language classifier. The exact source is preserved. The worker checks the IndicProcessor-rendered 256-token encoder limit or the B chat-template 1,024-token prompt limit before loading weights for generation. A token-budget violation becomes a failed job with `input_limit`. Neither stage silently truncates. Output generation retains the frozen 256-token budget.

### Job states and results

The lifecycle is `queued` → `running` → `completed`, `failed`, or `cancelled`. These terminal states are stable. Poll the returned UUID using the GET job endpoint. The job response contains:

- `job_id`, `state`, `mode`, `source_en`, `experimental`, `experimental_notice`, research and semantic-gate indicators, and UTC timestamps.
- `translation`, the original Hindi machine translation and its actual stage metadata, available after the translation succeeds.
- `transformation`, the experimental B output and its stage metadata, available if produced. For Translate it is always null. A failed experimental job can contain a translation and an explicitly partial transformation.
- `error`, a fixed public error code and message on failure or cancellation.
- `stages`, ordered execution records with `name`, `engine` and `elapsed_seconds`. The active record has null duration. A completed job retains the timings from both engines when applicable. [Stage definitions and benchmarking](phase6b1_latency.md)

Each model result contains `text`, exact model ID/revision/precision/backend/device, applicable adapter step and hash, prompt version, seed, decoder settings, input/output tokens, model generation seconds and tokens per second, peak allocated/reserved VRAM, finish reason and warnings. Generation latency excludes model loading and subprocess overhead. The experimental engines run sequentially. Use the execution records for the complete job timing.

The server rejects empty responses, malformed IPC results, mismatched model or request provenance, incorrect decoder metadata and unsupported output wrappers. The warning codes include `token_limit`, `incomplete_generation`, `repetition` (word and punctuation runs) and `hindi_script_check`. The warnings are heuristic. Translate may complete technically with a capped/repetitive output and explicit warnings. Experimental transformations fail if their intermediate translation ends abnormally or is repetitive, and an abnormal/repetitive B result is also marked failed. Produced text is retained for inspection. The original translation remains a distinct output throughout.

### Structured errors

HTTP errors use `{"error":{"code":"...","message":"..."}}`. Job execution failures use the same error object inside the job response. Validation never echoes invalid inputs or internal exception data.

| HTTP status | Typical code |
|---:|---|
| 403 | `experimental_disabled`, `forbidden_origin` |
| 404 | `job_not_found`, `not_found` |
| 422 | `invalid_request` |
| 429 | `queue_full` |
| 503 | `unavailable` |
| 500 | `internal_error` |

Asynchronous terminal failure codes include `input_limit`, `timeout`, `gpu_busy`, `configuration_invalid`, `worker_failure`, `invalid_output`, `translation_incomplete`, and `transformation_incomplete`. Cancellation records `cancelled`. Failed jobs are retained temporarily and can be examined with the job endpoint, which returns HTTP 200 with the recorded state. Jobs are in memory only; terminal records expire or may be evicted at capacity, and restart clears all records. There is no persisted request history or automatic GPU retry.

## Manual GPU integration checks

The implementation and CPU verification do not perform model inference. Use a short invented notice for this manual check. With the server running, use a second PowerShell terminal:

```powershell
$Base = 'http://127.0.0.1:8000/api/v1'
Invoke-RestMethod "$Base/health"
$Request = @{ source_en = 'The community library opens at 9 a.m. on Monday.' } | ConvertTo-Json
$Job = Invoke-RestMethod -Method Post -Uri "$Base/translate" -ContentType 'application/json' -Body $Request
do {
    Start-Sleep -Seconds 2
    $Job = Invoke-RestMethod "$Base/jobs/$($Job.job_id)"
    $Job.state
} while ($Job.state -in @('queued','running'))
$Job | ConvertTo-Json -Depth 10
```

Confirm `completed`, nonempty `translation.text`, `transformation=null`, IndicTrans2 revision `2cfd0a20057756d756bf3e53528f492afc52f91a`, FP16, and actual generation metadata. Check warnings and fidelity to the invented notice. Observe GPU residency if desired using `nvidia-smi` in a third terminal.

For experimental B, stop the server and explicitly enable the route before restarting:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\stop_backend.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_backend.ps1 -EnableExperimental
```

In the second terminal, verify the new instance before submitting an inference job:

```powershell
$Base = 'http://127.0.0.1:8000/api/v1'
(Invoke-RestMethod "$Base/capabilities").modes | ConvertTo-Json -Depth 4
```

The `simplify` and `explain` modes should both report `available: true`, `experimental: true`, and `requires_opt_in: true`. Use the same polling loop with `/simplify` or `/explain` and this request:

```powershell
$Request = @{ source_en = 'Please keep the receipt until your repair is complete.'; experimental_opt_in = $true } | ConvertTo-Json
$Job = Invoke-RestMethod -Method Post -Uri "$Base/simplify" -ContentType 'application/json' -Body $Request
do {
    Start-Sleep -Seconds 2
    $Job = Invoke-RestMethod "$Base/jobs/$($Job.job_id)"
    $Job.state
} while ($Job.state -in @('queued','running'))
$Job | ConvertTo-Json -Depth 10
```

Verify that the translation is preserved and that the transformation identifies Qwen revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, NF4/BF16, adapter step 300, and B's frozen prompt. Compare both outputs with the English source. A `failed` state with a preserved intermediate translation is an explicit experimental failure.

To inspect cancellation, submit a new job, store its ID and call `Invoke-RestMethod -Method Post -Uri "$Base/jobs/$($Job.job_id)/cancel"`. Verify that cancellation reaches a terminal state, GPU memory is released, and a subsequent job can execute. Test the bounded queue with several short submissions if needed. Stop the experimental server when done. Start with `-DisableExperimental` to force experimental features off, or set the real `.env` value to `false` and clear any inherited environment override for ordinary startup.

Keep the held-out and IN22 datasets outside these manual checks. The API's research-only designation and failed semantic gate remain unchanged.
