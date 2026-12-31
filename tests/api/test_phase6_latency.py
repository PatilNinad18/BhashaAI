"""CPU tests for the resident-worker protocol, integrity checks and job timings."""

import asyncio
import json
import sys
import tempfile
import unittest
from io import BytesIO
from threading import Lock
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from bhashaai.api import worker
from bhashaai.api.errors import ApiProblem
from bhashaai.api.jobs import JobManager
from bhashaai.api.schemas import JobState, TextRequest
from bhashaai.api.settings import Settings
from bhashaai.api.workers import SubprocessWorkers
from test_phase6_api import SELECTION, raw_result


class SessionTests(unittest.TestCase):
    def test_public_defaults_and_interpreter_identity(self):
        from bhashaai.api.frozen import ROOT, adapter_directory, inference_settings, system_for, verify_code
        from bhashaai.final_evaluation import _runtime_matches

        with patch.dict("os.environ", {}, clear=True):
            for engine, backend, venv in (("indic", "indictrans2", ".indic_venv"),
                                         ("qwen", "qwen", ".aiml_venv")):
                system = system_for(SELECTION, engine)
                verify_code(system)
                model, _, _ = inference_settings(system, engine)
                repository = "models--" + model.model_id.replace("/", "--")
                self.assertEqual(model.snapshot_path, ROOT / ".cache/models/hub" / repository
                                 / "snapshots" / system["revision"])
                expected = system["runtime"]
                self.assertNotIn("executable", expected)
                runtime = {**expected, "executable": str(ROOT / venv / "Scripts/python.exe")}
                self.assertTrue(_runtime_matches(runtime, expected, backend))
                self.assertFalse(_runtime_matches({**runtime, "executable": str(ROOT / "other/python.exe")},
                                                  expected, backend))
                self.assertFalse(_runtime_matches({**runtime, "python": "3.10.1"}, expected, backend))
            adapter = system_for(SELECTION, "qwen")["model"]["adapter"]
            self.assertEqual(adapter_directory(adapter), ROOT / "checkpoints/final-adapter")

    def test_research_locations_and_comparison_integrity(self):
        from hashlib import sha256
        from bhashaai.config import ROOT, _read_mapping
        from bhashaai.final_benchmarks import load_comparison

        with tempfile.TemporaryDirectory() as root, patch.dict("os.environ", {
                "BHAASHAAI_DATA_ROOT": root, "BHAASHAAI_CHECKPOINT_ROOT": "local-runs"}, clear=True):
            baseline = _read_mapping(ROOT / "configs/phase3_baseline.yaml")
            self.assertEqual(Path(baseline["dataset"]["directory"]), Path(root) / "processed/research-v1")
            self.assertEqual(Path(baseline["output_directory"]), Path(root) / "evaluation/phase3-baseline-v1")
            evaluation = _read_mapping(ROOT / "configs/phase5_evaluation.yaml")
            self.assertEqual(Path(evaluation["training_directory"]), ROOT / "local-runs/phase4-qlora-v1")
            record = SELECTION["development_comparison"]
            comparison = Path(root) / "evaluation/phase3-baseline-v1/comparison.json"
            comparison.parent.mkdir(parents=True)
            comparison.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_comparison(record)
            self.assertEqual(load_comparison({**record, "sha256": sha256(b"{}").hexdigest()}), {})

    def test_changed_public_selection_is_rejected(self):
        from bhashaai.api import frozen

        with tempfile.TemporaryDirectory() as root:
            changed = Path(root) / "selection.json"
            changed.write_bytes(frozen.SELECTION.read_bytes() + b"\n")
            with patch.object(frozen, "SELECTION", changed), self.assertRaisesRegex(ValueError, "selection differs"):
                frozen.load_selection()

    def test_local_paths_relocate_files_without_changing_frozen_identity(self):
        from bhashaai.api.frozen import adapter_directory, inference_settings, system_for, verify_code
        with tempfile.TemporaryDirectory() as root, patch.dict("os.environ", {}, clear=True):
            env_file = Path(root) / ".env"
            env_file.write_text("BHAASHAAI_MODEL_CACHE=unused\nBHAASHAAI_ADAPTER_DIR=adapter\n"
                                "BHAASHAAI_TEMP_DIR=temp\n", encoding="utf-8")
            with patch.dict("os.environ", {"BHAASHAAI_MODEL_CACHE": root}):
                settings = Settings.from_env(env_file=env_file)
            workers = SubprocessWorkers(settings, SELECTION)
            with patch("bhashaai.api.settings.ROOT", Path(root)):
                settings = Settings.from_env(env_file=env_file)
            self.assertEqual(settings.adapter_dir, Path(root) / "adapter")
            self.assertEqual(workers.settings.model_cache, Path(root))
            with patch.dict("os.environ", {"BHAASHAAI_MODEL_CACHE": root, "BHAASHAAI_ADAPTER_DIR": str(settings.adapter_dir)}):
                for engine in ("indic", "qwen"):
                    system = system_for(SELECTION, engine)
                    verify_code(system)
                    model, limits, generation = inference_settings(system, engine)
                    self.assertEqual(model.snapshot_path, Path(root) / "hub" / ("models--" + model.model_id.replace("/", "--"))
                                     / "snapshots" / system["revision"])
                    self.assertEqual(generation.max_new_tokens, 256)
                    self.assertEqual(limits.max_input_tokens, system["limits"]["max_input_tokens"])
                self.assertEqual(adapter_directory(system["model"]["adapter"]), settings.adapter_dir)

    def test_worker_streams_multiple_correlated_requests_and_closes_on_eof(self):
        requests = [{"request_id": key} for key in ("one", "two")]
        stream = BytesIO(b"".join(json.dumps(item).encode() + b"\n" for item in requests))
        output = BytesIO()
        with patch.object(worker.sys, "stdin", SimpleNamespace(buffer=stream)), \
                patch.object(worker, "ModelSession") as session:
            def generate(payload, progress):
                progress("generation")
                return {"fixture": True}

            session.return_value.generate.side_effect = generate
            worker._serve("indic", output)
            session.return_value.close.assert_called_once()
        frames = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(frames[0], {"version": 1, "ready": "indic"})
        self.assertEqual([frame["request_id"] for frame in frames[1:]], ["one", "one", "two", "two"])
        self.assertEqual([frames[1]["stage"], frames[3]["stage"]], ["generation", "generation"])

    def test_qwen_warm_context_is_request_local_and_token_limit_still_applies(self):
        from bhashaai.api.frozen import system_for
        from bhashaai.inference import GenerationResult, ModelMetadata
        from bhashaai.prompts import InferenceRequest

        class Tokenizer:
            count = 10

            def apply_chat_template(self, *args, **kwargs):
                return {"input_ids": SimpleNamespace(shape=(1, self.count))}

        class Raw:
            _lock = Lock()
            _closed = False
            _model = object()
            tokenizer = Tokenizer()
            prompts = []

            def _get_tokenizer(self):
                return self.tokenizer

            def prepare(self):
                return self._model

            def _generate(self, request, settings, messages):
                self.tokenizer.apply_chat_template(messages)
                self.prompts.append(json.loads(messages[1]["content"]))
                return GenerationResult(request, "सरल", ModelMetadata("id", "rev", "nf4", "bf16", "backend", "gpu"),
                                        None, "version", 42, {}, "timestamp")

        session = worker.ModelSession("qwen")
        session.backend = Raw()
        session.system = system_for(SELECTION, "qwen")
        session.limits = SimpleNamespace(max_input_tokens=1024)
        session.generation = None
        events = []
        with patch("bhashaai.finetuned.assert_active") as active:
            for source, context in (("First", "पहला"), ("Second", "दूसरा")):
                result = session._transform(InferenceRequest(source, "simplify"), context, events.append)
                self.assertTrue(result.model.adapter_enabled)
                self.assertEqual(session.backend.prompts[-1], {"source_en": source, "machine_translation_hi": context})
            self.assertEqual(events, ["generation", "generation"])
            self.assertEqual(active.call_count, 2)
            session.backend.tokenizer.count = 1025
            with self.assertRaises(ApiProblem) as failure:
                session._transform(InferenceRequest("Long", "explain"), "अनुवाद", events.append)
            self.assertEqual(failure.exception.code, "input_limit")
            self.assertNotIn("apply_chat_template", vars(session.backend.tokenizer))

    def test_idle_setting(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / ".env"
            path.write_text("BHAASHAAI_WORKER_IDLE_SECONDS=0.25", encoding="utf-8")
            with patch.dict("os.environ", {}, clear=True):
                self.assertEqual(Settings.from_env(env_file=path).worker_idle_seconds, .25)
        for seconds in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                Settings(worker_idle_seconds=seconds)

    def test_real_file_stamp_detects_replacement_and_missing_artifact(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "weights"
            path.write_bytes(b"one")
            model = SimpleNamespace(snapshot_path=path.parent)
            system = {"code_sha256": {}, "model": {"snapshot_sha256": {path.name: "fixture"}, "adapter": None}}
            session = worker.ModelSession("indic")
            session.system, session.model = system, model
            session.stamp = worker._artifact_stamp("indic", system, model)
            session._check()
            path.write_bytes(b"changed")
            with self.assertRaises(ApiProblem) as failure:
                session._check()
            self.assertEqual(failure.exception.code, "configuration_invalid")
            path.unlink()
            with self.assertRaises(ApiProblem):
                session._check()

    def test_session_checks_once_and_keeps_gpu_lease_until_close(self):
        events = []

        @contextmanager
        def lease():
            events.append("locked")
            yield
            events.append("released")

        @dataclass
        class Result:
            response: str

        class Backend:
            model = None

            def _prepare_tokenizer(self):
                events.append("tokenizer")

            def _prepare_model(self):
                if self.model is None:
                    events.append("loaded")
                    self.model = object()
                return self.model

            def generate(self, request, settings):
                self._prepare_model()
                return Result(request.source)

        @contextmanager
        def factory(*args):
            yield Backend()
            events.append("closed")

        payload = {"version": 1, "request_id": "fixture", "mode": "translate", "source_en": "One", "translation_hi": None}
        session = worker.ModelSession("indic")
        self.addCleanup(session.close)
        with patch.object(worker, "_verified_settings", return_value=(None, None, None, None, "stamp")) as verify, \
                patch.object(worker, "_artifact_stamp", return_value="stamp") as stamp, \
                patch("bhashaai.experiment._gpu_process_lock", lease), \
                patch("bhashaai.indictrans2.open_indictrans2", factory):
            first, second = [], []
            self.assertEqual(session.generate(payload, first.append)["response"], "One")
            self.assertEqual(session.generate({**payload, "source_en": "Two"}, second.append)["response"], "Two")
            verify.assert_called_once()
            self.assertEqual(first, ["snapshot_verification", "model_loading", "tokenization",
                                     "model_loading", "generation", "cleanup"])
            self.assertEqual(second, ["session_check", "tokenization", "generation", "cleanup"])
            self.assertEqual(events, ["locked", "tokenizer", "loaded"])
            stamp.return_value = "changed"
            with self.assertRaises(ApiProblem) as failure:
                session.generate(payload, second.append)
            self.assertEqual(failure.exception.code, "configuration_invalid")
            session.close()
            self.assertEqual(events[-2:], ["closed", "released"])


def fixture_command(engine):
    # Real OS pipes and child lifetime, with no model imports or GPU calls.
    result = raw_result(engine, "unused", "translate" if engine == "indic" else "simplify")
    script = f"""import json, sys, time
def send(frame):
    print(json.dumps(frame), flush=True)
send({{"version": 1, "ready": "{engine}"}})
result = json.loads({json.dumps(result, ensure_ascii=True)!r})
first = True
for line in sys.stdin:
    request = json.loads(line)
    frame = {{"version": 1, "request_id": request["request_id"]}}
    phases = ["snapshot_verification", "model_loading"] if first else ["session_check"]
    first = False
    for name in phases + ["tokenization", "generation"]:
        send(dict(frame, stage=name))
    if request["source_en"] == "block":
        time.sleep(60)
    result["request"]["source"] = request["source_en"]
    result["request"]["mode"] = request["mode"]
    send(dict(frame, stage="cleanup"))
    send(dict(frame, ok=True, result=result))
"""
    return [sys.executable, "-u", "-c", script]


class ResidentWorkerTests(unittest.IsolatedAsyncioTestCase):
    def setup_workers(self, **options):
        workers = SubprocessWorkers(Settings(**options), SELECTION)
        self.addAsyncCleanup(workers.close)
        command = patch.object(workers, "_command", side_effect=fixture_command)
        command.start()
        self.addCleanup(command.stop)
        return workers

    async def test_reuse_switch_and_shutdown(self):
        workers = self.setup_workers()
        phases = []

        def progress(engine, name):
            phases.append((engine, name))

        await workers.generate("indic", "one", "translate", progress=progress)
        first = workers._process
        self.assertIn(("indic", "snapshot_verification"), phases)
        phases.clear()
        await workers.generate("indic", "two", "translate", progress=progress)
        self.assertIs(first, workers._process)
        self.assertEqual([name for _, name in phases], ["session_check", "tokenization", "generation", "cleanup"])
        phases.clear()
        await workers.generate("qwen", "two", "simplify", "अनुवाद", progress=progress)
        self.assertEqual(phases[:2], [("indic", "worker_unloading"), ("qwen", "worker_startup")])
        self.assertEqual(first.returncode, 0)
        second = workers._process
        await workers.close()
        self.assertEqual(second.returncode, 0)
        self.assertIsNone(workers._process)

    async def test_idle_expiry_and_zero_disables_residency(self):
        workers = self.setup_workers(worker_idle_seconds=.02)
        await workers.generate("indic", "one", "translate")
        first = workers._process
        await asyncio.wait_for(workers._idle_task, timeout=5)
        self.assertEqual(first.returncode, 0)
        self.assertIsNone(workers._process)
        await workers.generate("indic", "two", "translate")
        self.assertIsNot(first, workers._process)
        await workers.close()
        immediate = self.setup_workers(worker_idle_seconds=0)
        await immediate.generate("indic", "three", "translate")
        self.assertIsNone(immediate._process)

    async def test_idle_exit_distinguishes_grace_timeout_from_child_failure(self):
        for tail, expected in (("time.sleep(30)", "grace_timeout"), ("sys.exit(7)", "eof")):
            workers = self.setup_workers(worker_idle_seconds=.02, worker_stop_seconds=.2)
            command = fixture_command("indic")
            command[-1] += tail + "\n"
            with patch.object(workers, "_command", return_value=command), \
                    self.assertLogs("uvicorn.error", level="WARNING") as logs:
                await workers.generate("indic", "one", "translate")
                process = workers._process
                await asyncio.wait_for(workers._idle_task, timeout=10)
                self.assertIsNone(workers._process)
                self.assertNotEqual(process.returncode, 0)
                self.assertIn("reason=idle termination=" + expected, logs.output[-1])
                if expected == "eof":
                    self.assertEqual(process.returncode, 7)

    async def test_job_timings_privacy_and_cancel_warm_child(self):
        workers = self.setup_workers()
        manager = JobManager(workers.settings, workers)
        await manager.start()
        self.addAsyncCleanup(manager.close)
        source = "private source fixture"
        with self.assertLogs("uvicorn.error", level="INFO") as logs:
            first = manager.submit("translate", TextRequest(source_en=source))
            await asyncio.wait_for(manager.jobs[first.job_id].done.wait(), 10)
            done = manager.get(first.job_id)
            self.assertEqual(done.state, JobState.COMPLETED)
            self.assertEqual([s.name for s in done.stages], ["queue_wait", "worker_startup", "snapshot_verification",
                             "model_loading", "tokenization", "generation", "cleanup"])
            self.assertTrue(all(s.elapsed_seconds >= 0 for s in done.stages))
            child = workers._process
            active = manager.submit("translate", TextRequest(source_en="block"))
            for _ in range(500):
                if manager.get(active.job_id).stages[-1].name == "generation":
                    break
                await asyncio.sleep(.01)
            self.assertIsNone(manager.get(active.job_id).stages[-1].elapsed_seconds)
            cancelled = await asyncio.wait_for(manager.cancel(active.job_id), 5)
            self.assertEqual(cancelled.state, JobState.CANCELLED)
            self.assertEqual(cancelled.stages[-1].name, "worker_unloading")
            self.assertIsNotNone(child.returncode)
            self.assertIsNone(workers._process)
        transcript = "\n".join(logs.output)
        self.assertIn(first.job_id, transcript)
        self.assertIn("stage=generation", transcript)
        self.assertIn("error=cancelled", transcript)
        self.assertNotIn(source, transcript)
        self.assertNotIn(done.translation.text, transcript)
