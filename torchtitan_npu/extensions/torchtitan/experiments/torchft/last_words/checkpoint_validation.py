# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# This source code is licensed under the BSD-style license found in LICENSE.

"""Read-only filesystem checks shared by recovery and checkpoint retention."""

import logging
import os
import re
import stat
from functools import partial
from pathlib import Path

from .checkpoint_schema import validate_metadata_coverage, validate_state_schema
from .worker import read_json

logger = logging.getLogger(__name__)


def contained(root, path):
    root, path = Path(root).resolve(), Path(path)
    resolved = path.resolve()
    if resolved == root or not resolved.is_relative_to(root) or path.is_symlink():
        raise ValueError(f"Refusing checkpoint path outside its root: {path}")
    return resolved


def validate_storage_ranges(path):
    import torch.distributed.checkpoint as dcp

    path = Path(path).resolve()
    contained(path, path / ".metadata")
    metadata = dcp.FileSystemReader(path).read_metadata()
    if metadata.storage_data is None:
        raise ValueError("Checkpoint has no filesystem storage map")
    validate_metadata_coverage(metadata)
    sizes = {}
    for entry in metadata.storage_data.values():
        name = entry.relative_path
        if name not in sizes:
            shard = contained(path, path / name)
            # Probe read access without blocking on a malformed FIFO shard.
            fd = os.open(shard, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
            try:
                info = os.fstat(fd)
            finally:
                os.close(fd)
            if not stat.S_ISREG(info.st_mode) or not info.st_size:
                raise ValueError(f"Invalid checkpoint shard: {shard}")
            sizes[name] = info.st_size
        if entry.offset < 0 or entry.length <= 0 or sizes[name] < entry.offset + entry.length:
            raise ValueError(f"Checkpoint shard is truncated: {path / name}")
    return metadata.state_dict_metadata


def load_train_progress(path):
    validate_storage_ranges(path)
    return _read_train_progress(path)


def _read_train_progress(path):
    import torch.distributed.checkpoint as dcp

    states = {"train_state": {"step": 0, "last_words_num_updates": 0}}
    dcp.load(states, checkpoint_id=path, no_dist=True)
    return states["train_state"]


def load_torchft_progress(path):
    import torch.distributed.checkpoint as dcp

    states = {"torchft": {"step": 0, "batches_committed": 0}}
    dcp.load(states, checkpoint_id=path, no_dist=True)
    return states["torchft"]


def validate_rng_cursor(path, marker, num_shards, *, expected_device_type, keys):
    import torch.distributed.checkpoint as dcp

    if (
        type(num_shards) is not int
        or num_shards < 1
        or marker.get("rng_schema") != 1
        or marker.get("rng_shards") != num_shards
    ):
        raise ValueError("Cursor RNG schema or shard count differs")
    # Reject incomplete layouts before DCP planning wraps the missing-key error.
    for rank in range(num_shards):
        for field in ("schema", "device_type", "python", "cpu", "numpy"):
            prefix = f"last_words_rng.rank_{rank}.{field}"
            if not any(key == prefix or key.startswith(prefix + ".") for key in keys):
                raise ValueError(f"Cursor has no complete RNG stream for shard {rank}")
    headers = {"last_words_rng": {f"rank_{rank}": {"schema": 0, "device_type": ""} for rank in range(num_shards)}}
    dcp.load(headers, checkpoint_id=path, no_dist=True)
    for rank in range(num_shards):
        header = headers["last_words_rng"][f"rank_{rank}"]
        if (
            type(header["schema"]) is not int
            or header["schema"] != 1
            or not isinstance(header["device_type"], str)
            or not header["device_type"]
            or (expected_device_type is not None and header["device_type"] != expected_device_type)
        ):
            raise ValueError(f"Cursor RNG schema or device type differs for shard {rank}")
        if header["device_type"] != "cpu":
            name = f"last_words_rng.rank_{rank}.accelerator"
            metadata = keys.get(name)
            import torch
            from torch.distributed.checkpoint.metadata import TensorStorageMetadata

            if (
                not isinstance(metadata, TensorStorageMetadata)
                or metadata.properties.dtype != torch.uint8
                or len(metadata.size) != 1
                or metadata.size[0] <= 0
            ):
                raise ValueError(f"Cursor has no valid accelerator RNG stream for shard {rank}")


def has_confirmed_save_result(path, manifest, *, allow_missing_legacy_receipt=False):
    """Only an explicitly selected v1 checkpoint may omit the receipt."""
    version = manifest.get("format_version")
    if type(version) is not int or version not in (1, 2):
        raise ValueError(f"Unsupported emergency checkpoint format version: {version!r}")
    if read_json(path / "publication.json").get("success") is not True:
        raise ValueError("Emergency checkpoint publication failed")
    receipt = path / "service-result.json"
    try:
        result = read_json(receipt)
    except FileNotFoundError:
        if version == 1:
            return allow_missing_legacy_receipt
        result = None
    except (ValueError, OSError) as error:
        logger.warning("Unreadable service receipt %s: %s", receipt, error)
        result = None
    try:
        binding = read_json(path / "coordinator-binding.json")
    except (ValueError, OSError) as error:
        logger.warning("Unreadable coordinator binding in %s: %s", path, error)
        return False
    return (
        isinstance(binding, dict)
        and binding.get("run_id") == manifest["run_id"]
        and type(binding.get("replica_id")) is int
        and binding["replica_id"] == manifest["replica_id"]
        and type(binding.get("round")) is int
        and binding["round"] == 1
        and isinstance(binding.get("instance"), str)
        and bool(binding["instance"])
        and isinstance(result, dict)
        and result.get("success") is True
        and result.get("run_id") == binding["run_id"]
        and type(result.get("replica_id")) is int
        and result["replica_id"] == binding["replica_id"]
        and type(result.get("round")) is int
        and result["round"] == binding["round"]
        and result.get("coordinator_instance") == binding["instance"]
    )


def recovery_preflight(
    path,
    manifest,
    num_replicas,
    *,
    expected_model=None,
    expected_cursors=None,
    expected_device_type=None,
    tokenizer_sha256=None,
):
    path = Path(path).resolve()
    model = contained(path, path / "model")
    validate_state_schema(
        validate_storage_ranges(model), manifest.get("recovery_schema"), kind="model", expected=expected_model
    )
    expected = {key: manifest["state"][key] for key in ("step", "last_words_num_updates")}
    if _read_train_progress(model) != expected:
        raise ValueError("Model progress differs from manifest")
    # Older candidates may declare TorchFT progress. Never silently ignore a declared recovery constraint.
    if "torchft" in manifest:
        progress = manifest["torchft"]
        if (
            not isinstance(progress, dict)
            or set(progress) != {"step", "batches_committed"}
            or any(type(value) is not int or value < 0 for value in progress.values())
            or type(manifest.get("event_id")) is not int
            or manifest["event_id"] <= 0
            or type(manifest.get("membership_epoch")) is not int
            or manifest["membership_epoch"] < 0
        ):
            raise ValueError("Invalid elastic checkpoint progress/identity")
        if load_torchft_progress(path / "model") != progress:
            raise ValueError("TorchFT progress differs from manifest")
    if set(manifest["cursors"]) != {str(replica) for replica in range(num_replicas)}:
        raise ValueError("Candidate does not contain every replica cursor")
    for slot, entry in manifest["cursors"].items():
        if entry["path"] != f"cursors/replica-{slot}":
            raise ValueError(f"Cursor path does not belong to replica {slot}")
        source = contained(path, path / entry["path"])
        metadata = validate_storage_ranges(source)
        marker = read_json(source / "last_words_cursor.json")
        validate_tokenizer(marker, tokenizer_sha256 or manifest.get("tokenizer_sha256"))
        validate_state_schema(
            metadata,
            marker.get("recovery_schema"),
            kind="cursor",
            expected=(expected_cursors or {}).get(int(slot)),
        )
        if "rng_schema" in manifest:
            if (
                manifest["rng_schema"] != 1
                or type(manifest.get("rng_shards")) is not int
                or manifest["rng_shards"] <= 0
            ):
                raise ValueError("Invalid checkpoint RNG recovery schema")
            validate_rng_cursor(
                source, marker, manifest["rng_shards"], expected_device_type=expected_device_type, keys=metadata
            )
        if (
            marker["signature"] != manifest["signature"]
            or marker["state"] != entry["state"]
            or any(entry["state"][key] > value for key, value in expected.items())
        ):
            raise ValueError("Candidate has no compatible safe replica cursor")


class IncompatibleCheckpointError(ValueError):
    """A readable checkpoint identifies a different training configuration."""


def _validate_digest(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("Malformed checkpoint SHA-256 digest")
    return value


def validate_tokenizer(record, expected_digest):
    # Legacy checkpoints predate asset binding. New records carry the active job's digest even after a legacy resume.
    if "tokenizer_sha256" not in record:
        return
    digest = _validate_digest(record["tokenizer_sha256"])
    if expected_digest is not None and digest != expected_digest:
        raise IncompatibleCheckpointError("Checkpoint tokenizer assets differ")


def validate_identity(record, signature, compatible_signatures, tokenizer_sha256, *, cursor_dirs, root):
    if not isinstance(record, dict):
        raise ValueError("Invalid checkpoint identity record")
    saved_signature = _validate_digest(record.get("signature"))
    foreign_config = saved_signature not in (signature, *compatible_signatures)
    try:
        validate_tokenizer(record, tokenizer_sha256)
        if foreign_config:
            raise IncompatibleCheckpointError("Checkpoint configuration differs")
    except IncompatibleCheckpointError as mismatch:
        # A well-formed digest may still be corrupt. Only an independent cursor
        # from this checkpoint's lineage can corroborate a foreign identity.
        for directory in cursor_dirs:
            try:
                cursor = read_json(contained(root, directory / "last_words_cursor.json"))
            except (OSError, ValueError):
                continue
            if not isinstance(cursor, dict) or cursor.get("signature") != saved_signature:
                continue
            if cursor.get("tokenizer_sha256") == record.get("tokenizer_sha256") or (
                foreign_config and "tokenizer_sha256" not in cursor
            ):
                raise
        raise ValueError("Checkpoint identity is not corroborated by its cursor") from mismatch


def select_cursor(
    root,
    replica,
    state,
    *,
    signature,
    run_id,
    anchors,
    num_shards,
    expected_device_type,
    expected=None,
    tokenizer_sha256=None,
    replica_read=None,
    list_paths=None,
):
    """Rank compatible markers cheaply, then validate DCP in recovery order."""
    from torch.distributed.checkpoint.api import CheckpointException

    def list_local():
        # Path resolution can fail on one mount. Include it in the same
        # replica-wide decision as directory enumeration.
        replica_root = contained(root, Path(root) / f"ft-replicat-{replica}")
        branch = contained(replica_root, replica_root / run_id)
        return list(branch.glob("step-*"))

    # A step commits at most one update. The directory step bounds the best
    # possible (updates, step, path) before we open the marker. Imported
    # anchors have no directory step and use the requested boundary instead.
    paths: dict[Path, int | None] = {}
    candidates = list_paths(list_local) if list_paths else list_local()
    for path in candidates:
        suffix = path.name.removeprefix("step-")
        if suffix.isdecimal() and int(suffix) <= state["step"]:
            paths[path] = int(suffix)
    if replica in anchors:
        paths.setdefault(anchors[replica], None)

    def upper_bound(path: Path) -> tuple[int, int, str]:
        directory_step = paths[path]
        step = state["step"] if directory_step is None else directory_step
        return min(step, state["last_words_num_updates"]), step, str(path)

    best_key: tuple[int, int, str] | None = None
    best: tuple[Path, dict] | None = None

    def check_cursor(source):
        contained(root, source)
        record = read_json(source / "last_words_cursor.json")
        if record["signature"] != signature:
            return None
        validate_tokenizer(record, tokenizer_sha256)
        progress = record["state"]
        step, updates = progress["step"], progress["last_words_num_updates"]
        if type(step) is not int or type(updates) is not int or not 0 <= updates <= step:
            raise ValueError("Invalid cursor progress")
        if paths[source] is not None and step != paths[source]:
            raise ValueError("Cursor step differs from its directory")
        if step > state["step"] or updates > state["last_words_num_updates"]:
            return None
        key = (updates, step, str(source))
        if best_key is not None and key <= best_key:
            return None
        metadata = validate_storage_ranges(source)
        validate_state_schema(metadata, record.get("recovery_schema"), kind="cursor", expected=expected)
        if num_shards is not None:
            validate_rng_cursor(source, record, num_shards, expected_device_type=expected_device_type, keys=metadata)
        return key, record

    for source in sorted(paths, key=upper_bound, reverse=True):
        if best_key is not None and upper_bound(source) <= best_key:
            break
        try:
            read = partial(check_cursor, source)
            candidate = replica_read(read, every_rank=True) if replica_read else read()
            if candidate is not None:
                best_key, record = candidate
                best = source, record
        except (Exception, CheckpointException) as error:
            logger.warning("Ignoring incomplete cursor %s: %s", source, error)
    return best


def _periodic_identity_cursors(path, binding):
    # Replica 0's cursor lineage exists for every recoverable periodic checkpoint.
    root = path.parent
    run_id, anchors = binding["run_id"], binding["anchors"]
    replica_root = contained(root, root / "ft-replicat-0")
    branch = contained(replica_root, replica_root / run_id)
    yield branch / path.name
    anchor = anchors.get("0")
    if isinstance(anchor, str):
        yield root / anchor
    step = int(path.name.removeprefix("step-"))
    for cursor in branch.glob("step-*"):
        suffix = cursor.name.removeprefix("step-")
        if suffix.isdecimal() and int(suffix) < step:
            yield cursor


def read_periodic_binding(path, signature, compatible_signatures, tokenizer_sha256):
    binding = read_json(path / "last_words_binding.json")
    if not isinstance(binding, dict):
        raise ValueError("Invalid periodic binding")
    if binding.get("pending") is True:
        raise ValueError("Periodic checkpoint rewrite was not published")
    run_id = binding.get("run_id")
    if (
        not isinstance(run_id, str)
        or not run_id
        or Path(run_id).name != run_id
        or run_id in {".", ".."}
        or not isinstance(binding.get("anchors"), dict)
    ):
        raise ValueError("Invalid periodic cursor lineage")
    validate_identity(
        binding,
        signature,
        compatible_signatures,
        tokenizer_sha256,
        cursor_dirs=_periodic_identity_cursors(path, binding),
        root=path.parent,
    )
    return binding


def periodic_model_preflight(
    root,
    step,
    *,
    signature,
    num_replicas,
    num_shards=None,
    expected_model=None,
    compatible_signatures=(),
    tokenizer_sha256=None,
):
    """Validate the periodic model and return its bound cursor search parameters."""
    root = Path(root)
    path = contained(root, root / f"step-{step}")
    if not (path / ".metadata").is_file():
        raise ValueError("Periodic checkpoint metadata is missing")
    if step == 0:
        validate_storage_ranges(path)
        return signature, {}
    binding = read_periodic_binding(path, signature, compatible_signatures, tokenizer_sha256)
    validate_state_schema(
        validate_storage_ranges(path), binding.get("recovery_schema"), kind="model", expected=expected_model
    )
    if (
        binding.get("rng_schema") != 1
        or type(binding.get("rng_shards")) is not int
        or binding["rng_shards"] <= 0
        or (num_shards is not None and binding["rng_shards"] != num_shards)
    ):
        raise ValueError("Periodic checkpoint has no matching RNG recovery chain")
    num_shards = binding["rng_shards"]
    state = _read_train_progress(path)
    if state["step"] != step or any(binding["state"][key] != value for key, value in state.items()):
        raise ValueError("Periodic checkpoint binding progress differs")
    anchors = {}
    slots = {str(replica) for replica in range(num_replicas)}
    for slot, anchor in binding["anchors"].items():
        if not isinstance(anchor, str) or ".." in Path(anchor).parts or Path(anchor).is_absolute():
            raise ValueError("Invalid periodic cursor anchor")
        source = contained(root, root / anchor)
        if slot not in slots:
            raise ValueError("Periodic checkpoint refers to an unknown replica cursor")
        # Imported and emergency anchors identify their slot in the leaf name.
        # A previous periodic resume can instead bind a run's original step directory.
        parts = source.relative_to(root.resolve()).parts
        if len(parts) == 3 and parts[0] == f"ft-replicat-{slot}":
            matches = parts[2].startswith("step-") and parts[2][5:].isdecimal()
        else:
            matches = source.parent.name in {"cursors", "resume-anchors"} and source.name == f"replica-{slot}"
        if not matches:
            raise ValueError(f"Periodic checkpoint cursor path does not belong to replica {slot}")
        anchors[int(slot)] = source
    return binding["signature"], {
        "state": state,
        "run_id": binding["run_id"],
        "anchors": anchors,
        "num_shards": num_shards,
        "tokenizer_sha256": tokenizer_sha256 or binding.get("tokenizer_sha256"),
    }
