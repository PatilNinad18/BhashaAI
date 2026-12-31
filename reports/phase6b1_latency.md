# Phase 6B.1 · Local inference latency

The earlier backend spawned a fresh Python interpreter, hashed the local snapshot, loaded weights and exited on every request. The reported 114-second translation included those costs. Its individual stage durations are unknown. The new worker keeps the last successfully used engine resident for 120 idle seconds by default. Set `BHAASHAAI_WORKER_IDLE_SECONDS` in the project `.env` or the launching PowerShell process. Zero unloads after every request. Restart the backend after a change.

## What the timings measure

The job endpoint returns ordered `stages` records with `engine`, `name` and `elapsed_seconds`. A null duration marks an active stage. The workspace shows the latest stage and retains the completed breakdown under **Execution timings**. The terminal logs job IDs, engine, elapsed time, model identity, token counts, finish reason and fixed error codes. Long stages have a five-second elapsed-time update. Logs omit source text, generated text, prompts and exception details.

| Stage | Scope |
| --- | --- |
| `queue_wait` | Submission to dispatcher pickup |
| `worker_startup` | Creating the child and receiving its ready frame |
| `snapshot_verification` | Model-side imports, frozen selection, code, runtime, checkpoint and adapter verification |
| `session_check` | Checking the verified local file metadata before reusing a resident model |
| `model_loading` | GPU lease and tokenizer setup, then weight and adapter loading after the input budget check |
| `tokenization` | Preprocessing and encoding. The cold Qwen path also checks the rendered prompt before loading weights. |
| `generation` | Preparing the device inputs, generation, decoding and postprocessing |
| `cleanup` | Final artifact check, serialization, IPC and result validation |
| `worker_unloading` | Closing and reaping a worker due to a switch, immediate unload, failure or cancellation |

These are monotonic coordinator timings across IPC boundaries. A stage can occur more than once. The existing `translation.metrics.latency_seconds` and `transformation.metrics.latency_seconds` measure the narrower synchronized model generation interval. Idle expiry and shutdown happen outside the job and have separate terminal unload timings. Polling can miss brief stages while the completed trace retains them.

## Worker lifetime and integrity

Each child uses its existing environment and the unchanged, hash-pinned inference code. A new child fully verifies the selected snapshot and applicable adapter. The trusted local session compares file identities, sizes and timestamps before reuse and after generation. A changed or missing file fails the job and retires the worker. Metadata checks assume a trusted local installation. Restart before changing any artifacts. A new child repeats full verification.

The child retains the existing GPU process lock across its entire model residency. The parent serializes requests and waits for process exit before an engine switch. A hybrid request therefore releases IndicTrans2 before loading Qwen. Consecutive hybrid requests still require switches. Stop the service before starting another managed GPU workload. Cancellation and timeouts terminate and reap the child before releasing the job. Graceful shutdown closes the input pipe and allows the worker to release resources, with a bounded wait before forced termination.

## CPU measurements

One local CPU run per engine timed `_verified_settings` and the subsequent `_artifact_stamp` comparison using the respective existing model environment. The verification interval includes imports and configuration checks. It excludes interpreter startup, weight loading and inference.

| Engine | Full verification | Follow-up metadata check |
| --- | ---: | ---: |
| IndicTrans2 | 3.7547 s | 0.009622 s |
| Qwen with step-300 adapter | 11.9825 s | 0.010121 s |

These measurements establish the cost of those checks on this machine. End-to-end GPU latency and the warm-request speedup require the device run below.

The CPU regression run passed 29 API and worker tests, 126 tests in each model environment and 19 frontend tests. TypeScript, ESLint and the production build passed. The worker tests use real subprocess pipes with fixture responses and verify warm reuse, idle expiry, engine switching, cancellation, artifact changes and log privacy. The frontend tests use mocked HTTP responses.

## Manual RTX 4050 benchmark

Close other GPU sessions. Stop any existing backend and start a fresh instance in PowerShell. If the backend has already stopped, start directly.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\stop_backend.ps1
$env:BHAASHAAI_WORKER_IDLE_SECONDS = '120'
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_backend.ps1 -DisableExperimental
```

In a second PowerShell window, run the following with an invented notice. The output contains only timing and job metadata. The first request is cold after restart. The next three use the same source and run within the idle period.

```powershell
$base = 'http://127.0.0.1:8000/api/v1'
$body = @{ source_en = 'Please keep the receipt.' } | ConvertTo-Json
function Measure-Translation([string]$label) {
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $job = Invoke-RestMethod -Method Post -Uri "$base/translate" -ContentType 'application/json' -Body $body
    while ($job.state -in @('queued','running')) {
        Start-Sleep -Milliseconds 250
        $job = Invoke-RestMethod -Uri "$base/jobs/$($job.job_id)"
    }
    $clock.Stop()
    if ($job.state -ne 'completed') { throw "$($job.job_id) $($job.error.code)" }
    $stages = $job.stages
    $total = ($stages | Measure-Object -Property elapsed_seconds -Sum).Sum
    $metrics = $job.translation.metrics
    [pscustomobject]@{
        Run = $label
        Job = $job.job_id
        ServerSeconds = [math]::Round($total, 3)
        ClientSeconds = [math]::Round($clock.Elapsed.TotalSeconds, 3)
        GenerationSeconds = $metrics.latency_seconds
        OutputTokens = $metrics.output_tokens
        PeakGiB = $metrics.peak_vram_gib
    } | Format-List
    $stages | Format-Table engine,name,elapsed_seconds
}
Measure-Translation 'cold'
1..3 | ForEach-Object { Measure-Translation "warm-$_" }
```

Compare the cold server total with the median of the three warm totals. Warm traces should include `session_check` and omit startup, full verification and model loading. Check whether the remaining time is concentrated in generation. Client time includes HTTP and polling overhead. For an idle check, run `Start-Sleep -Seconds 125` and then `Measure-Translation 'after-idle'`. Look for `reason=idle` and a new cold trace. A separate terminal can monitor the GPU with `nvidia-smi --loop=1`.

For a switch check, restart with `-EnableExperimental`, use the local workspace and explicitly opt in to Simplify or Explain. Confirm the IndicTrans2 unload precedes Qwen startup. Cancel a running request and confirm the worker exits before the next request starts. Stop the backend with the shutdown script. The research-only designation, failed semantic gate and 535 deferred audit decisions still apply.
