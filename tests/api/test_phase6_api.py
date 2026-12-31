import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from bhashaai.api.app import create_app
from bhashaai.api.errors import ApiProblem
from bhashaai.api.frozen import load_selection, system_for
from bhashaai.api.jobs import JobManager
from bhashaai.api.schemas import JobState, TextRequest
from bhashaai.api.settings import Settings
from bhashaai.api.workers import SubprocessWorkers, validate_generation

SELECTION = load_selection()


def raw_result(engine, source, mode, text=None, *, finish="eos", tokens=12):
    system = system_for(SELECTION, engine)
    model = {key: system["model"][key] for key in ("model_id", "revision", "precision", "compute_dtype", "backend")}
    model["device"] = system["runtime"]["gpu"]["device"]
    if engine == "qwen":
        model.update(adapter_sha256=system["adapter_sha256"], adapter_step=300, adapter_enabled=True)
    return {"request": {"source": source, "mode": mode, "variant": "zero-shot"},
            "response": text if text is not None else "यह मूल अनुवाद है।" if engine == "indic" else "यह सरल जवाब है।",
            "model": model, "prompt_version": system["prompt_version"], "decoding": system["decoding"], "seed": system["seed"],
            "metrics": {"input_tokens": 20, "output_tokens": tokens, "latency_seconds": 1.0, "tokens_per_second": 12.0,
                        "peak_vram_gib": 1.0, "peak_reserved_vram_gib": 2.0, "finish_reason": finish,
                        "reached_token_limit": tokens == 256}}


def stage(engine, source, mode, **kwargs):
    return validate_generation(raw_result(engine, source, mode, **kwargs), system_for(SELECTION, engine), source, mode)


class MockWorkers:
    def __init__(self, *, error_engine=None, blocked=False, capped_engine=None):
        self.calls = []
        self.error_engine = error_engine
        self.blocked = blocked
        self.capped_engine = capped_engine
        self.active = 0
        self.peak_active = 0
        self.cleaned = 0

    async def generate(self, engine, source, mode, translation=None, *, progress):
        progress(engine, "generation")
        self.active += 1
        self.peak_active = max(self.peak_active, self.active)
        self.calls.append((engine, source, mode, translation))
        try:
            if self.blocked:
                await asyncio.sleep(100)
            if engine == self.error_engine:
                raise ApiProblem("gpu_busy")
            if engine == self.capped_engine:
                return stage(engine, source, mode, finish="token_limit", tokens=256)
            return stage(engine, source, mode)
        finally:
            self.active -= 1
            self.cleaned += 1


def wait_http(client, job_id):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        job = client.get(f"/api/v1/jobs/{job_id}").json()
        if job["state"] in {"completed", "failed", "cancelled"}:
            return job
        time.sleep(.01)
    raise AssertionError("Mock job did not finish.")


class ExperimentalConfigurationTests(unittest.TestCase):
    FLAG = "BHAASHAAI_ENABLE_EXPERIMENTAL"

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.env_file = self.root / ".env"

    def test_dotenv_default_and_example_are_not_runtime_configuration(self):
        (self.root / ".env.example").write_text(f"{self.FLAG}=true\n", encoding="utf-8")
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(Settings.from_env(env_file=self.env_file).experimental_enabled)
            self.env_file.write_text(f"{self.FLAG}=true\n", encoding="utf-8")
            self.assertTrue(Settings.from_env(env_file=self.env_file).experimental_enabled)
            self.assertNotIn(self.FLAG, os.environ)

    def test_bom_boolean_parsing_and_process_precedence(self):
        for encoding in ("utf-8-sig", "utf-16"):
            self.env_file.write_text(f'{self.FLAG}="  TrUe  "\n', encoding=encoding)
            with patch.dict(os.environ, {}, clear=True):
                self.assertTrue(Settings.from_env(env_file=self.env_file).experimental_enabled)
                os.environ[self.FLAG] = " FALSE "
                self.assertFalse(Settings.from_env(env_file=self.env_file).experimental_enabled)
                self.env_file.write_text(f"{self.FLAG}=false\n", encoding=encoding)
                os.environ[self.FLAG] = " 1 "
                self.assertTrue(Settings.from_env(env_file=self.env_file).experimental_enabled)
                os.environ[self.FLAG] = "maybe"
                with self.assertRaisesRegex(ValueError, "must be true or false"):
                    Settings.from_env(env_file=self.env_file)

    def test_factory_capabilities_opt_in_and_restart(self):
        self.env_file.write_text(f"{self.FLAG}=true\n", encoding="utf-8")
        with patch.dict(os.environ, {}, clear=True), patch("bhashaai.api.settings.ROOT", self.root):
            worker = MockWorkers()
            with TestClient(create_app(workers=worker), base_url="http://127.0.0.1") as client:
                modes = client.get("/api/v1/capabilities").json()["modes"]
                for mode in ("simplify", "explain"):
                    self.assertTrue(modes[mode]["available"])
                    self.assertTrue(modes[mode]["requires_opt_in"])
                    self.assertEqual(client.post(f"/api/v1/{mode}", json={"source_en": "Test."}).status_code, 403)
                    response = client.post(f"/api/v1/{mode}", json={"source_en": "Test.", "experimental_opt_in": True})
                    self.assertEqual(response.status_code, 202)
                    self.assertEqual(wait_http(client, response.json()["job_id"])["state"], "completed")
                self.env_file.write_text(f"{self.FLAG}=false\n", encoding="utf-8")
                self.assertTrue(client.get("/api/v1/capabilities").json()["modes"]["simplify"]["available"])
            # Configuration is captured once per instance, and a new instance sees the new file.
            with TestClient(create_app(workers=MockWorkers()), base_url="http://127.0.0.1") as restarted:
                self.assertFalse(restarted.get("/api/v1/capabilities").json()["modes"]["simplify"]["available"])
                self.assertEqual(restarted.post("/api/v1/simplify", json={"source_en": "Test.", "experimental_opt_in": True}).status_code, 403)
            os.environ[self.FLAG] = "true"
            with TestClient(create_app(workers=MockWorkers()), base_url="http://127.0.0.1") as overridden:
                self.assertTrue(overridden.get("/api/v1/capabilities").json()["modes"]["explain"]["available"])

    def test_duplicate_launcher_refuses_to_replace_stale_control(self):
        from bhashaai.api import __main__ as launcher

        control = self.root / ".cache" / "api-control.json"
        control.parent.mkdir()
        original = json.dumps({"pid": 123, "token": "a" * 32})
        control.write_text(original, encoding="utf-8")
        with patch.object(launcher, "ROOT", self.root), patch.object(launcher.Settings, "from_env", return_value=Settings(experimental_enabled=True)), \
                patch.object(launcher, "_serve") as serve:
            with self.assertRaisesRegex(SystemExit, "wait for shutdown before restarting"):
                launcher.main()
            serve.assert_not_called()
        self.assertEqual(control.read_text(encoding="utf-8"), original)

    @unittest.skipUnless(os.name == "nt", "Windows PowerShell script regression")
    def test_startup_switches_override_inherited_flag(self):
        from bhashaai.api.settings import ROOT

        stub = self.root / "fake-python.ps1"
        stub.write_text('Write-Output "FLAG=$env:BHAASHAAI_ENABLE_EXPERIMENTAL"\nexit 0\n', encoding="utf-8")
        env = {**os.environ, "BHAASHAAI_API_PYTHON": str(stub), self.FLAG: "false"}
        command = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ROOT / "scripts/start_backend.ps1")]
        enabled = subprocess.run([*command, "-EnableExperimental"], env=env, capture_output=True, text=True, timeout=30, check=True)
        self.assertIn("FLAG=true", enabled.stdout)
        env[self.FLAG] = "true"
        disabled = subprocess.run([*command, "-DisableExperimental"], env=env, capture_output=True, text=True, timeout=30, check=True)
        self.assertIn("FLAG=false", disabled.stdout)

    @unittest.skipUnless(os.name == "nt", "Windows PowerShell script regression")
    def test_shutdown_wait_does_not_report_success_before_exit(self):
        from bhashaai.api.settings import ROOT

        scripts = self.root / "scripts"
        scripts.mkdir()
        script = scripts / "stop_backend.ps1"
        shutil.copyfile(ROOT / "scripts/stop_backend.ps1", script)
        cache = self.root / ".cache"
        cache.mkdir()
        control = cache / "api-control.json"
        token = "a" * 32
        control.write_text(json.dumps({"pid": os.getpid(), "token": token}), encoding="utf-8")
        result = subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), "-WaitSeconds", "1"],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 1)
        self.assertTrue(control.exists())
        self.assertTrue((cache / f"api-stop-{token}").exists())
        self.assertIn("Shutdown is still in progress", result.stdout)


class EndpointTests(unittest.TestCase):
    def client(self, settings=None, workers=None):
        return TestClient(create_app(settings or Settings(), workers=workers or MockWorkers()), base_url="http://127.0.0.1")

    def test_health_capabilities_models_and_offline_swagger(self):
        workers = MockWorkers()
        with self.client(workers=workers) as client:
            self.assertEqual(client.get("/api/v1/health").json()["status"], "ok")
            caps = client.get("/api/v1/capabilities").json()
            self.assertFalse(caps["modes"]["simplify"]["available"])
            self.assertEqual(caps["indic_input_tokens"], 256)
            self.assertEqual(caps["semantic_acceptance_gate"], "failed")
            models = client.get("/api/v1/models").json()
            self.assertEqual(len(models["models"]), 5)
            self.assertNotRegex(json.dumps(models), r"(?i)[a-z]:[\\/]|/users/|/home/")
            self.assertNotIn("executable", json.dumps(models))
            self.assertNotIn("directory", json.dumps(models))
            self.assertEqual(next(m for m in models["models"] if m["id"] == "B")["adapter_step"], 300)
            paths = client.get("/openapi.json").json()["paths"]
            self.assertEqual(set(paths), {f"/api/v1/{path}" for path in ("health", "capabilities", "models", "translate", "simplify", "explain", "jobs/{job_id}", "jobs/{job_id}/cancel")})
            swagger = client.get("/docs").text
            self.assertIn("/docs-assets/swagger-ui-bundle.js", swagger)
            self.assertNotIn("cdn.jsdelivr", swagger)
            self.assertIn('"validatorUrl": null', swagger)
            self.assertEqual(client.get("/docs-assets/swagger-ui.css").status_code, 200)
            self.assertEqual(client.get("/docs-assets/swagger-ui-bundle.js").status_code, 200)
            self.assertEqual(workers.calls, [])

    def test_request_validation_and_no_input_echo(self):
        with self.client() as client:
            for payload in ({"source_en": "  "}, {"source_en": "x" * 6001}, {"source_en": 123},
                            {"source_en": "PRIVATE-FIXTURE", "source_language": "fr"},
                            {"source_en": "Example", "target_language": "ta"}, {"source_en": "Test", "unknown": "x"},
                            {"source_en": "\u0000"}):
                response = client.post("/api/v1/translate", json=payload)
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json()["error"]["code"], "invalid_request")
                self.assertNotIn("PRIVATE-FIXTURE", response.text)
            self.assertEqual(client.get("/api/v1/jobs/unknown").status_code, 404)
            self.assertEqual(client.get("/missing").json()["error"]["code"], "not_found")

    def test_local_origin_and_host_restrictions(self):
        with self.client() as client:
            self.assertEqual(client.get("/api/v1/health", headers={"Origin": "https://example.org"}).status_code, 403)
            self.assertEqual(client.get("/api/v1/health", headers={"Host": "example.org"}).status_code, 403)
            response = client.options("/api/v1/translate", headers={"Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["access-control-allow-origin"], "http://localhost:5173")
            self.assertEqual(client.get("/api/v1/health").headers["cache-control"], "no-store")
        for options in ({"host": "0.0.0.0"}, {"cors_origins": ("https://example.org",)}, {"queue_capacity": 0}, {"job_timeout_seconds": float("inf")}):
            with self.assertRaises(ValueError):
                Settings(**options)

    def test_translate_job_and_terminal_cancel(self):
        worker = MockWorkers()
        source = "  Please wait.\nKeep the receipt. "
        with self.client(workers=worker) as client:
            response = client.post("/api/v1/translate", json={"source_en": source})
            self.assertEqual(response.status_code, 202)
            job = wait_http(client, response.json()["job_id"])
            self.assertEqual(job["state"], "completed")
            self.assertEqual(job["source_en"], source)
            self.assertIsNone(job["transformation"])
            self.assertEqual(job["translation"]["metrics"]["finish_reason"], "eos")
            self.assertEqual(worker.calls, [("indic", source, "translate", None)])
            cancelled = client.post(f"/api/v1/jobs/{job['job_id']}/cancel").json()
            self.assertEqual(cancelled["state"], "completed")

    def test_experimental_requires_both_opt_ins_and_exact_context(self):
        for mode in ("simplify", "explain"):
            with self.client() as client:
                self.assertEqual(client.post(f"/api/v1/{mode}", json={"source_en": "Test.", "experimental_opt_in": True}).status_code, 403)
            worker = MockWorkers()
            with self.client(Settings(experimental_enabled=True), worker) as client:
                self.assertEqual(client.post(f"/api/v1/{mode}", json={"source_en": "Test."}).status_code, 403)
                job_id = client.post(f"/api/v1/{mode}", json={"source_en": "Test.", "experimental_opt_in": True}).json()["job_id"]
                job = wait_http(client, job_id)
                self.assertEqual(job["state"], "completed")
                self.assertTrue(job["experimental"])
                self.assertIn("may change facts", job["experimental_notice"])
                self.assertEqual(worker.calls[1], ("qwen", "Test.", mode, job["translation"]["text"]))
                self.assertEqual(job["transformation"]["model"]["adapter_step"], 300)

    def test_failed_or_capped_transform_preserves_intermediate(self):
        for worker, error in ((MockWorkers(error_engine="qwen"), "gpu_busy"),
                              (MockWorkers(capped_engine="qwen"), "transformation_incomplete"),
                              (MockWorkers(capped_engine="indic"), "translation_incomplete")):
            with self.client(Settings(experimental_enabled=True), worker) as client:
                job_id = client.post("/api/v1/simplify", json={"source_en": "Test.", "experimental_opt_in": True}).json()["job_id"]
                job = wait_http(client, job_id)
                self.assertEqual(job["state"], "failed")
                self.assertEqual(job["error"]["code"], error)
                self.assertIsNotNone(job["translation"])
                if error == "translation_incomplete":
                    self.assertEqual(len(worker.calls), 1)
                    self.assertIsNone(job["transformation"])
                if error == "transformation_incomplete":
                    self.assertIn("token_limit", job["transformation"]["warnings"])

    def test_output_validation_and_repetition_warnings(self):
        engine, source, mode = "indic", "Test.", "translate"
        system = system_for(SELECTION, engine)
        cases = []
        for key, value in (("response", ""), ("response", "<think>internal</think>"), ("response", 123), ("prompt_version", "changed")):
            result = raw_result(engine, source, mode)
            result[key] = value
            cases.append(result)
        invalid_tokens = raw_result(engine, source, mode)
        invalid_tokens["metrics"]["input_tokens"] = 257
        cases.append(invalid_tokens)
        invalid_identity = raw_result(engine, source, mode)
        invalid_identity["model"]["revision"] = "bad"
        cases.append(invalid_identity)
        for result in cases:
            with self.assertRaisesRegex(ApiProblem, "invalid or empty"):
                validate_generation(result, system, source, mode)
        self.assertIn("repetition", stage(engine, source, mode, text="ठीक है।.............").warnings)
        self.assertIn("repetition", stage(engine, source, mode, text="हाँ हाँ हाँ हाँ हाँ").warnings)
        self.assertIn("token_limit", stage(engine, source, mode, finish="token_limit", tokens=256).warnings)


class LifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def wait_state(self, manager, key, state):
        for _ in range(200):
            if manager.get(key).state == state:
                return manager.get(key)
            await asyncio.sleep(.005)
        self.fail(f"Job did not reach {state}")

    async def test_bounded_queue_and_queued_running_cancellation(self):
        worker = MockWorkers(blocked=True)
        manager = JobManager(Settings(queue_capacity=1, retained_jobs=4), worker)
        await manager.start()
        self.addAsyncCleanup(manager.close)
        a = manager.submit("translate", TextRequest(source_en="A")).job_id
        await self.wait_state(manager, a, JobState.RUNNING)
        b = manager.submit("translate", TextRequest(source_en="B")).job_id
        with self.assertRaisesRegex(ApiProblem, "queue is full"):
            manager.submit("translate", TextRequest(source_en="C"))
        self.assertEqual((await manager.cancel(b)).state, JobState.CANCELLED)
        self.assertEqual((await manager.cancel(a)).state, JobState.CANCELLED)
        self.assertEqual(worker.cleaned, 1)
        worker.blocked = False
        c = manager.submit("translate", TextRequest(source_en="C")).job_id
        await self.wait_state(manager, c, JobState.COMPLETED)
        self.assertEqual(worker.peak_active, 1)
        self.assertEqual([call[1] for call in worker.calls], ["A", "C"])

    async def test_timeout_reaps_worker_and_queue_continues(self):
        worker = MockWorkers(blocked=True)
        manager = JobManager(Settings(job_timeout_seconds=.05), worker)
        await manager.start()
        self.addAsyncCleanup(manager.close)
        a = manager.submit("translate", TextRequest(source_en="A")).job_id
        job = await self.wait_state(manager, a, JobState.FAILED)
        self.assertEqual(job.error.code, "timeout")
        self.assertEqual(worker.active, 0)
        worker.blocked = False
        b = manager.submit("translate", TextRequest(source_en="B")).job_id
        await self.wait_state(manager, b, JobState.COMPLETED)

    async def test_shutdown_cancels_active_and_pending_and_clears_text(self):
        worker = MockWorkers(blocked=True)
        manager = JobManager(Settings(), worker)
        await manager.start()
        a = manager.submit("translate", TextRequest(source_en="A")).job_id
        await self.wait_state(manager, a, JobState.RUNNING)
        b = manager.submit("translate", TextRequest(source_en="B")).job_id
        active, queued = manager.jobs[a], manager.jobs[b]
        await manager.close()
        self.assertEqual(active.view.state, JobState.CANCELLED)
        self.assertEqual(queued.view.state, JobState.CANCELLED)
        self.assertEqual(worker.active, 0)
        self.assertEqual(manager.jobs, {})

    async def test_expired_terminal_jobs_are_removed(self):
        manager = JobManager(Settings(retention_seconds=.03), MockWorkers())
        await manager.start()
        self.addAsyncCleanup(manager.close)
        a = manager.submit("translate", TextRequest(source_en="A")).job_id
        await self.wait_state(manager, a, JobState.COMPLETED)
        await asyncio.sleep(.04)
        with self.assertRaisesRegex(ApiProblem, "does not exist"):
            manager.get(a)


class WorkerTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_subprocess_ipc_correlation_and_failure(self):
        workers = SubprocessWorkers(Settings(), SELECTION)
        self.addAsyncCleanup(workers.close)
        script = """import sys,json
print(json.dumps({'version':1,'ready':'indic'}))
x=json.loads(sys.stdin.readline())
print(json.dumps({'version':1,'request_id':x['request_id'],'ok':True,'result':{}}))
"""
        for command, code in (("import sys;sys.exit(1)", "worker_failure"),
                              ("print('not JSON')", "invalid_output"),
                              (script.replace("x['request_id']", "'wrong'"), "invalid_output"),
                              (script.replace("'ok':True,'result':{}", "'stage':'private text'"), "invalid_output")):
            with patch.object(workers, "_command", return_value=[sys.executable, "-u", "-c", command]):
                with self.assertRaises(ApiProblem) as failure:
                    await workers.generate("indic", "Sample", "translate")
                self.assertEqual(failure.exception.code, code)
                self.assertIsNone(workers._process)

    async def test_real_subprocess_cancel_waits_for_child_exit(self):
        workers = SubprocessWorkers(Settings(worker_stop_seconds=.2), SELECTION)
        processes = []
        real_spawn = asyncio.create_subprocess_exec

        async def track(*args, **kwargs):
            proc = await real_spawn(*args, **kwargs)
            processes.append(proc)
            return proc

        with patch.object(workers, "_command", return_value=[sys.executable, "-c", "import time,sys; sys.stdin.read(); time.sleep(60)"]), \
                patch("bhashaai.api.workers.asyncio.create_subprocess_exec", side_effect=track):
            task = asyncio.create_task(workers.generate("indic", "Test.", "translate"))
            for _ in range(200):
                if processes:
                    break
                await asyncio.sleep(.005)
            self.assertEqual(len(processes), 1)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertIsNotNone(processes[0].returncode)
            self.assertFalse(workers._stage_lock.locked())

    async def test_actual_cross_process_lock_without_gpu(self):
        from bhashaai import experiment
        with tempfile.TemporaryDirectory() as temporary:
            fixture = str(Path(temporary) / "src/bhashaai/experiment.py")
            script = "from bhashaai import experiment; import sys; experiment.__file__=sys.argv[1]\ntry:\n with experiment._gpu_process_lock(): print('acquired')\nexcept RuntimeError: print('busy')"
            with patch.object(experiment, "__file__", fixture):
                with experiment._gpu_process_lock():
                    busy = subprocess.run([sys.executable, "-c", script, fixture], capture_output=True, text=True, check=True)
                free = subprocess.run([sys.executable, "-c", script, fixture], capture_output=True, text=True, check=True)
            self.assertEqual(busy.stdout.strip(), "busy")
            self.assertEqual(free.stdout.strip(), "acquired")

    async def test_worker_actual_input_limit_error_without_model(self):
        from bhashaai.api import worker
        from bhashaai.indictrans2 import IndicInputTooLong
        payload = {"version": 1, "request_id": "fixture", "mode": "translate", "source_en": "Test.", "translation_hi": None}
        class Stub:
            def _prepare_tokenizer(self):
                pass
            def _prepare_model(self):
                raise AssertionError("Input must fail before loading.")
            def generate(self, request, settings):
                raise IndicInputTooLong([300], 256)
        with patch.object(worker, "_verified_settings", return_value=(None, None, None, None, None)), \
                patch("bhashaai.experiment._gpu_process_lock", return_value=nullcontext()), \
                patch("bhashaai.indictrans2.open_indictrans2", return_value=nullcontext(Stub())):
            with self.assertRaisesRegex(ApiProblem, "exceeds the frozen token"):
                worker.generate("indic", payload)
