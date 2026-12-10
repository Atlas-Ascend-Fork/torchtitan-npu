# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# This source code is licensed under the BSD-style license found in LICENSE.

"""Four-NPU single emergency save and numerical cases; launches owned test jobs only."""

import argparse
import hashlib
import json
import math
import os
import re
import runpy
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from contextlib import suppress
from pathlib import Path

from tests.integration_tests import OverrideDefinitions

_SERVICE = runpy.run_path(
    str(
        Path(__file__).resolve().parents[2]
        / "torchtitan_npu/extensions/torchtitan/experiments/torchft/last_words/service.py"
    )
)


def start_child(command, **kwargs):
    return subprocess.Popen(command, start_new_session=True, **kwargs)


def stop_children(children):
    # The test runner acts as an external job manager; production never kills peers.
    groups = {child.pid for child in children}
    for group in groups:
        with suppress(ProcessLookupError):
            os.killpg(group, signal.SIGTERM)
    # The outer runner allows ten seconds total. A launcher may exit before its workers.
    deadline = time.monotonic() + 5
    while groups and time.monotonic() < deadline:
        for child in children:
            child.poll()
        for group in groups.copy():
            try:
                os.killpg(group, 0)
            except ProcessLookupError:
                groups.remove(group)
        if groups:
            time.sleep(0.05)
    for group in groups:
        with suppress(ProcessLookupError):
            os.killpg(group, signal.SIGKILL)
    deadline = time.monotonic() + 2
    for child in children:
        child.wait(timeout=max(0, deadline - time.monotonic()))


SCENARIOS = ("emergency_save", "numerical")
# Pre-fix reference for this regression and its LF-normalized Python source manifest.
BASELINE_COMMIT = "71f3a5d47e0b004fc085a7ccb42d7479430f0e3e"
BASELINE_SOURCE_SHA256 = "fbec18ec60828852cbcdbe678bcb94baed4bb27b7f6aa4090140d2b76b05d42f"


def build_last_words_test_list():
    return [
        OverrideDefinitions(
            test_name=f"dsv4_torchft_last_words_{scenario}_2x2",
            ngpu=4,
            check_loss=False,
            test_descr=(
                "TorchFT single-writer emergency save without automatic relaunch"
                if scenario == "emergency_save"
                else "TorchFT shared-initial-state numerical equality with optional historical baseline"
            ),
            train_script="tests/integration_tests/run_last_words.sh",
            override_args=[(f"--scenario={scenario}",)],
            timeout=7200 if os.environ.get("LAST_WORDS_COMPILE_BACKEND") else 2400,
        )
        for scenario in SCENARIOS
    ]


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def verify_fault_injection(folder, phase, scenario, fault_step):
    path = folder / "evidence/injected-replica-1-rank-0.json"
    value = json.loads(path.read_text())
    if value["point"] != "boundary_process_exit" or value["step"] != fault_step:
        raise AssertionError(f"Wrong fault point or generation: {phase}/{scenario}, {value}")
    injections = [value]
    # Preserve each generation before the next phase overwrites per-rank files.
    (folder / "evidence" / f"injections-{phase}.json").write_text(json.dumps(injections))
    return injections


def run_phase(
    folder,
    *,
    phase,
    scenario,
    devices,
    fault_step=3,
    source=None,
    steps=6,
    interval=100,
    seq_len=256,
    recipe="reference",
    resume_path=None,
    initial_root=None,
):
    recipe = os.environ.get("LAST_WORDS_RECIPE", recipe)
    if os.environ.get("LAST_WORDS_COMPILE_BACKEND"):
        recipe = os.environ.get("LAST_WORDS_COMPILE_RECIPE", recipe)
        seq_len = int(os.environ.get("LAST_WORDS_COMPILE_SEQ_LEN", seq_len))
    if recipe not in ("reference", "npu"):
        raise ValueError("Unknown last-words operator recipe")
    required_free_bytes = 96 * 1024**3
    run_id = f"st-{phase}-{uuid.uuid4().hex}"
    folder.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(folder).free < required_free_bytes:
        raise OSError("Insufficient checkpoint reserve for the NPU case")
    port = free_port()
    lighthouse_log = (folder / f"lighthouse-{phase}.log").open("w")
    is_fault = phase == "fault"
    enabled = is_fault or phase in ("current_on", "resume")
    if os.environ.get("LAST_WORDS_COORDINATION_BACKEND", "service") != "service":
        raise ValueError("Only the service coordination backend is supported")
    binary = Path(sys.executable).with_name("torchft_lighthouse")
    lighthouse_command = [
        str(binary) if binary.is_file() else "torchft_lighthouse",
        "--bind",
        f"127.0.0.1:{port}",
        "--min_replicas",
        "2",
    ]
    lighthouse = start_child(lighthouse_command, stdout=lighthouse_log, stderr=subprocess.STDOUT)
    children, logs = [], []
    service = None
    service_thread = None
    session_dir = folder / f"service-{phase}"
    train_script = Path(__file__).with_name("last_words_train_probe.py").resolve()
    started = time.monotonic()
    try:
        if enabled:
            service = _SERVICE["ServiceServer"](("127.0.0.1", 0))
            _SERVICE["prepare_session"](
                service,
                session_dir,
                address=f"http://127.0.0.1:{service.server_port}",
                run_id=run_id,
                num_replicas=2,
                world_size=2,
                heartbeat_seconds=30,
                startup_seconds=900,
                timeout_seconds=180,
            )
            service_thread = threading.Thread(target=service.serve_forever, daemon=True)
            service_thread.start()
        time.sleep(1)
        if lighthouse is not None and lighthouse.poll() is not None:
            raise RuntimeError("TorchFT Lighthouse failed to start")
        for replica in range(2):
            device_start, device_end = replica * 2, replica * 2 + 2
            env = dict(
                os.environ,
                TORCHFT_LIGHTHOUSE=f"http://127.0.0.1:{port}",
                ASCEND_RT_VISIBLE_DEVICES=",".join(devices[device_start:device_end]),
                TORCHFT_REPLICA_ID=str(replica),
                TORCHFT_MIN_REPLICA_SIZE="2",
                LAST_WORDS_TEST_PHASE=phase,
                LAST_WORDS_TEST_STEPS=str(steps),
                LAST_WORDS_TEST_INTERVAL=str(interval),
                LAST_WORDS_TEST_SEQ_LEN=str(seq_len),
                LAST_WORDS_TEST_RUN_ID=run_id,
                LAST_WORDS_TEST_REPLICA=str(replica),
                LAST_WORDS_TEST_SCENARIO=scenario,
                LAST_WORDS_TEST_FAULT_STEP=str(fault_step),
                LAST_WORDS_TEST_EVIDENCE=str(folder / "evidence"),
                OMP_NUM_THREADS="2",
                CPU_AFFINITY_CONF="0",
            )
            # The replicas are independent torchrun jobs on the same host.
            # Reserve a 16-device HCCL port block for each job.
            # The suite can run both four-device cases concurrently on one host.
            base_port = (
                int(env.get("HCCL_IF_BASE_PORT", "61000")) + (32 if scenario == "numerical" else 0) + 16 * replica
            )
            if not 1024 <= base_port <= 65535 - 15:
                raise ValueError("HCCL_IF_BASE_PORT must allow two consecutive 16-port blocks")
            env["HCCL_IF_BASE_PORT"] = str(base_port)
            if initial_root is not None:
                env["LAST_WORDS_TEST_INITIAL_ROOT"] = str(initial_root)
            if resume_path is not None:
                env["LAST_WORDS_TEST_RESUME_PATH"] = str(resume_path)
            if os.environ.get("LAST_WORDS_COMPILE_BACKEND"):
                for key in ("TORCHINDUCTOR_CACHE_DIR", "TORCHINDUCTOR_NPU_EXT_CACHE_DIR"):
                    env[key] = str(folder / "compile-cache" / run_id / key.lower())
            if enabled:
                env["LAST_WORDS_SESSION_FILE"] = str(session_dir / f"replica-{replica}.json")
            current_root = Path(__file__).resolve().parents[2]
            dependencies = [
                str(Path(path).resolve())
                for path in env.get("PYTHONPATH", "").split(os.pathsep)
                if path and Path(path).resolve() != current_root
            ]
            env["PYTHONPATH"] = os.pathsep.join([str(source or current_root), *dependencies])
            log = (folder / f"{phase}-replica-{replica}.log").open("w")
            logs.append(log)
            compile_backend = os.environ.get("LAST_WORDS_COMPILE_BACKEND")
            worker = [str(train_script)]
            if compile_backend:
                worker = [
                    "--no-python",
                    "bash",
                    str(train_script.with_name("run_last_words.sh")),
                    "--compile-worker",
                    sys.executable,
                    str(train_script),
                ]
            command = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--nproc-per-node=2",
                "--rdzv-backend=c10d",
                "--rdzv-endpoint=localhost:0",
                "--max-restarts=0",
                *worker,
                "--module=last_words_small_config",
                "--config=deepseek_v4_small_torchft",
                f"--output-dir={folder}",
            ]
            env["LAST_WORDS_RECIPE"] = recipe
            children.append(start_child(command, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT))
        deadline = time.monotonic() + max(3000 if os.environ.get("LAST_WORDS_COMPILE_BACKEND") else 660, steps * 30)
        candidate_root = folder / "checkpoint/last_words" / run_id
        while any(child.poll() is None for child in children):
            if time.monotonic() > deadline:
                raise TimeoutError(f"Last-words {phase}/{scenario} phase timed out")
            if not is_fault and any(child.poll() not in (None, 0) for child in children):
                raise RuntimeError(f"A replica failed during {phase}/{scenario}")
            time.sleep(0.5)
        if not is_fault:
            if any(child.returncode != 0 for child in children):
                raise RuntimeError(f"{phase} training did not finish")
            if enabled:
                result = json.loads((session_dir / "result.json").read_text())
                if not result["success"] or result["round"] != 0 or result["replica_id"] is not None:
                    raise AssertionError("Normal training requires explicit completion from every rank")
            return None
        verify_fault_injection(folder, phase, scenario, fault_step)
        result = json.loads((session_dir / "result.json").read_text())
        grant = json.loads((session_dir / "grant.json").read_text())
        if result["success"] is not True or any(
            record["run_id"] != run_id or record["replica_id"] != 0 or record["round"] != 1
            for record in (grant, result)
        ):
            raise AssertionError("Fault in replica 1 requires replica 0 to succeed as the only round-1 writer")
        candidates = list(candidate_root.glob("replica-*/manifest.json"))
        if len(candidates) != 1:
            raise AssertionError(f"Single-writer fault must publish exactly one complete candidate: {len(candidates)}")
        selected = candidates[0]
        # torchrun succeeds only when every worker exits with code zero.
        if children[0].returncode != 0:
            raise AssertionError("The healthy writer did not exit cleanly")
        writer_log = (folder / "fault-replica-0.log").read_text()
        for rank in (0, 1):
            if f"Writer rank {rank} completed last-words save at {selected.parent}" not in writer_log:
                raise AssertionError(f"Writer rank {rank} did not complete the final save barrier")
        saved = json.loads(selected.read_text())
        receipt = json.loads((selected.parent / "service-result.json").read_text())
        if (
            selected.parent.name != "replica-0"
            or saved["replica_id"] != 0
            or saved["run_id"] != run_id
            or any(
                receipt[key] != result[key]
                for key in ("run_id", "round", "replica_id", "coordinator_instance", "success")
            )
            or grant["coordinator_instance"] != result["coordinator_instance"]
        ):
            raise AssertionError("Emergency checkpoint writer or service identity differs from the grant and result")
        if saved["state"]["step"] != fault_step - 1:
            raise AssertionError("Checkpoint must preserve the last completed update before injection")
        return selected
    finally:
        stop_children([*children, lighthouse])
        if service_thread is not None and service_thread.is_alive():
            service.shutdown()
            service_thread.join(timeout=3)
        if service is not None:
            service.server_close()
        lighthouse_log.close()
        for log in logs:
            log.close()
        (folder / f"timing-{phase}.json").write_text(json.dumps({"seconds": time.monotonic() - started}))


def verified_baseline(folder):
    baseline = os.environ.get("LAST_WORDS_BASELINE_REPO")
    if not baseline or not (Path(baseline) / "torchtitan_npu").is_dir():
        raise ValueError(
            "Numerical case requires LAST_WORDS_BASELINE_REPO containing the original full source snapshot"
        )
    baseline_root = Path(baseline).resolve()
    if (baseline_root / ".git").exists():
        baseline_commit = subprocess.check_output(["git", "-C", baseline, "rev-parse", "HEAD"], text=True).strip()
        if baseline_commit != BASELINE_COMMIT:
            raise ValueError(f"Expected numerical baseline {BASELINE_COMMIT}, found {baseline_commit}")
        if subprocess.check_output(["git", "-C", baseline, "status", "--porcelain", "--untracked-files=no"], text=True):
            raise ValueError("Numerical baseline requires a clean tracked source checkout")
    hashes = {
        path.relative_to(baseline_root).as_posix(): hashlib.sha256(
            path.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        for package in ("torchtitan_npu", "torchtitan_npu_recipes")
        for path in (baseline_root / package).rglob("*.py")
    }
    if hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() != BASELINE_SOURCE_SHA256:
        raise ValueError(f"Numerical baseline Python sources differ from {BASELINE_COMMIT}")
    evidence = {"repository": str(baseline_root), "commit": BASELINE_COMMIT, "python_sha256": hashes}
    (folder / "baseline-source.json").write_text(json.dumps(evidence, sort_keys=True))
    return baseline_root


def numerical_inputs(evidence, steps):
    # Global batch 8 across four ranks with local batch 1 gives two microbatches per step.
    expected = {
        f"input-step-{step}-microbatch-{microbatch}-replica-{replica}-rank-{rank}.json"
        for step in range(1, steps + 1)
        for microbatch in range(2)
        for replica in range(2)
        for rank in range(2)
    }
    found = {path.name for path in evidence.glob("input-step-*.json")}
    if found != expected:
        raise AssertionError(
            f"Input evidence in {evidence}: missing {sorted(expected - found)}, extra {sorted(found - expected)}"
        )
    inputs = {}
    for name in sorted(expected):
        digest = json.loads((evidence / name).read_text())["batch"]
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise AssertionError(f"Invalid batch SHA-256: {evidence / name}")
        inputs[name] = digest
    return inputs


def numerical_case(folder, devices):
    baseline_root = verified_baseline(folder) if os.environ.get("LAST_WORDS_BASELINE_REPO") else None
    phases = ["current_off", "current_on"]
    if baseline_root is not None:
        phases.insert(0, "baseline_off")
    else:
        print("Historical baseline NOT tested. Set LAST_WORDS_BASELINE_REPO for the three-way comparison.")
    init = folder / "initial"
    run_phase(init, phase="init", scenario="numerical", devices=devices, initial_root=init / "shared-state")
    values = []
    baseline_inputs = None
    steps = 6
    for phase in phases:
        target = folder / phase
        target.mkdir()
        run_phase(
            target,
            phase=phase,
            scenario="numerical",
            devices=devices,
            source=baseline_root if phase == "baseline_off" else None,
            steps=steps,
            initial_root=init / "shared-state",
        )
        inputs = numerical_inputs(target / "evidence", steps)
        if baseline_inputs is None:
            baseline_inputs = inputs
        else:
            for name, digest in inputs.items():
                if digest != baseline_inputs[name]:
                    raise AssertionError(f"Training input differs from {phases[0]}: {phase}/{name}")
        initial = list((target / "evidence").glob(f"initial-loaded-{phase}-*.json"))
        if len(initial) != 4:
            raise AssertionError(f"Missing complete initial-state load evidence: {phase}")
        for replica in range(2):
            for rank in range(2):
                saved_model = json.loads((init / "evidence" / f"initial-saved-replica-0-rank-{rank}.json").read_text())
                saved_cursor = json.loads(
                    (init / "evidence" / f"initial-saved-replica-{replica}-rank-{rank}.json").read_text()
                )
                expected = {**saved_model, "cursor": saved_cursor["cursor"], "rng": saved_cursor["rng"]}
                actual = json.loads(
                    (target / "evidence" / f"initial-loaded-{phase}-replica-{replica}-rank-{rank}.json").read_text()
                )
                if actual != expected:
                    raise AssertionError(
                        "Complete initial model/optimizer/scheduler/progress, own cursor or RNG differs: "
                        f"{phase}, replica={replica}, rank={rank}"
                    )
        metrics = {}
        sources = list((target / "evidence").glob(f"source-{phase}-*.json"))
        expected_root = baseline_root if phase == "baseline_off" else Path(__file__).resolve().parents[2]
        feature = expected_root / "torchtitan_npu/extensions/torchtitan/experiments/torchft"
        expected_sources = {"trainer": feature / "trainer.py"}
        if phase != "baseline_off":
            expected_sources["checkpoint"] = feature / "last_words/checkpoint.py"
        if len(sources) != 4:
            raise AssertionError(f"Missing production source evidence: {phase}")
        for path in sources:
            sources_loaded = {name: Path(source).resolve() for name, source in json.loads(path.read_text()).items()}
            if phase == "baseline_off":
                checkpoint = sources_loaded.pop("checkpoint")
                if checkpoint.parts[-4:] != ("torchtitan", "experiments", "torchft", "checkpoint.py"):
                    raise AssertionError(f"Unexpected baseline checkpointer: {checkpoint}")
            if sources_loaded != expected_sources:
                raise AssertionError(f"Wrong production source loaded in {phase}: {path.read_text()}")
        for path in (target / "evidence").glob(f"metrics-{phase}-*.json"):
            value = json.loads(path.read_text())
            if not all(math.isfinite(item) for item in value.values()):
                raise AssertionError("Non-finite full-precision training metric")
            metrics[path.name.replace(phase, "phase")] = {key: item.hex() for key, item in value.items()}
        if len(metrics) != steps * 4:
            raise AssertionError(f"Missing full-precision per-rank metrics: {phase} has {len(metrics)} entries")
        values.append(metrics)
    if any(value != values[0] for value in values[1:]):
        raise AssertionError(f"Loss/gradient norm are not bitwise equal across {phases}")
    print(f"Verified full-precision loss/gradient norm equality from one initial checkpoint across {phases}")


def verify_resume(folder, manifest_path, fault_folder, steps=6):
    manifest = json.loads(manifest_path.read_text())
    saved_step = manifest["state"]["step"]
    writer = manifest["replica_id"]
    for replica in range(2):
        cursor_step = manifest["cursors"][str(replica)]["state"]["step"]
        for rank in range(2):
            suffix = f"replica-{replica}-rank-{rank}.json"
            loaded = json.loads((folder / "evidence" / f"loaded-resume-{suffix}").read_text())
            model = json.loads(
                (
                    fault_folder / "evidence" / f"completed-step-{saved_step}-replica-{writer}-rank-{rank}.json"
                ).read_text()
            )
            cursor = json.loads((fault_folder / "evidence" / f"completed-step-{cursor_step}-{suffix}").read_text())
            if loaded["model"] != model["model"] or loaded["cursor"] != cursor["cursor"]:
                raise AssertionError(
                    f"Resume did not restore complete model/optimizer/progress or own cursor: {suffix}"
                )
            if loaded["rng"] != cursor["rng"] or loaded["live_rng"] != cursor["rng"]:
                raise AssertionError(f"Resume did not restore own RNG: {suffix}")
            if loaded["progress"] != manifest["state"] or loaded["next_step"] != saved_step + 1:
                raise AssertionError(f"Resume started at the wrong completed update: {suffix}")
            for step in range(saved_step + 1, steps + 1):
                value = json.loads((folder / "evidence" / f"metrics-resume-step-{step}-{suffix}").read_text())
                if not all(math.isfinite(item) for item in value.values()):
                    raise AssertionError(f"Non-finite resumed metric: step={step}, {suffix}")
            completed = json.loads((folder / "evidence" / f"completed-step-{steps}-{suffix}").read_text())
            expected_updates = manifest["state"]["last_words_num_updates"] + steps - saved_step
            if (
                completed["progress"]["step"] != steps
                or completed["progress"]["last_words_num_updates"] != expected_updates
            ):
                raise AssertionError(f"Resume did not commit every requested update: {suffix}")
    (folder / "resume-verified.json").write_text(
        json.dumps(dict(passed=True, checkpoint=str(manifest_path), saved_step=saved_step, final_step=steps, ranks=4))
    )


def main():
    def interrupted(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--scenario", choices=SCENARIOS, default="emergency_save")
    args = parser.parse_args()
    folder = Path(args.output_dir).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    devices = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3").split(",")
    if len(set(devices[:4])) != 4 or not all(devices[:4]):
        raise ValueError("The last-words integration case requires four distinct assigned NPUs")
    devices = devices[:4]
    if args.scenario == "numerical":
        numerical_case(folder, devices)
        return
    manifest = run_phase(folder, phase="fault", scenario=args.scenario, devices=devices)
    resumed = folder / "resume"
    run_phase(resumed, phase="resume", scenario=args.scenario, devices=devices, resume_path=manifest.parent, interval=1)
    checkpoint = resumed / "checkpoint"
    retained = {path.name for path in checkpoint.glob("step-*") if path.is_dir()}
    if retained != {"step-5", "step-6"}:
        raise AssertionError(f"Expected the last two periodic checkpoints after resume, got {retained}")
    for step in (5, 6):
        path = checkpoint / f"step-{step}" / "last_words_binding.json"
        binding = json.loads(path.read_text())
        if binding.get("pending") or binding["state"]["step"] != step:
            raise AssertionError(f"Expected a published checkpoint binding for step {step} at {path}")
    verify_resume(resumed, manifest, folder)
    print(
        f"Verified {args.scenario}: one 2x2 NPU candidate at {manifest}, externally loaded and trained through step 6"
    )


if __name__ == "__main__":
    main()
