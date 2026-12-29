import csv
import json
import urllib.request
from collections import defaultdict
from pathlib import Path

from .config import sha256_file
from .errors import GateError


def load_manifest(path):
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise GateError(f"Reference manifest does not exist: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text())
    except json.JSONDecodeError as error:
        raise GateError(f"Invalid reference manifest JSON: {error}") from error
    if manifest.get("approval_required") is not True:
        raise GateError("Reference manifest must declare approval_required: true")
    return manifest


def download_reference(manifest_path, output_path):
    manifest = load_manifest(manifest_path)
    source = manifest.get("source", {})
    url = source.get("url")
    expected_hash = source.get("sha256")
    if not isinstance(url, str) or not url.startswith("https://"):
        raise GateError("Reference source URL must be an HTTPS URL")
    if not isinstance(expected_hash, str) or len(expected_hash) != 64:
        raise GateError("Reference source SHA-256 is missing or invalid")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".download")
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            temporary.write_bytes(response.read())
        actual_hash = sha256_file(temporary)
        if actual_hash != expected_hash:
            raise GateError(f"Downloaded reference SHA-256 mismatch: expected {expected_hash}, got {actual_hash}")
        expected_bytes = source.get("bytes")
        if expected_bytes is not None and temporary.stat().st_size != expected_bytes:
            raise GateError("Downloaded reference byte count does not match the manifest")
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {
        "output": str(output),
        "sha256": sha256_file(output),
        "bytes": output.stat().st_size,
        "source_url": url,
        "source_commit": source.get("commit"),
    }


def prepare_reference(manifest_path, input_path, output_path):
    manifest = load_manifest(manifest_path)
    source = manifest.get("source", {})
    subset = manifest.get("subset", {})
    input_path = Path(input_path)
    output = Path(output_path)
    if input_path.resolve() == output.resolve():
        raise GateError("Reference input and output paths must differ; refusing to overwrite the source CSV")
    if not input_path.is_file():
        raise GateError(f"Full reference CSV does not exist: {input_path}")
    actual_input_hash = sha256_file(input_path)
    if actual_input_hash != source.get("sha256"):
        raise GateError("Full reference CSV does not match the pinned source SHA-256")
    limit = subset.get("max_rows_per_source_label")
    if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
        raise GateError("subset.max_rows_per_source_label must be a positive integer")
    groups = defaultdict(int)
    selected = []
    with input_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "source_file" not in reader.fieldnames or "label" not in reader.fieldnames:
            raise GateError("Full reference CSV needs source_file and label columns")
        fieldnames = reader.fieldnames
        for row in reader:
            key = (row["source_file"], row["label"])
            if groups[key] >= limit:
                continue
            groups[key] += 1
            selected.append(row)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".prepare")
    try:
        with temporary.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(selected)
        actual_hash = sha256_file(temporary)
        expected_hash = subset.get("sha256")
        if actual_hash != expected_hash:
            raise GateError(f"Prepared subset SHA-256 mismatch: expected {expected_hash}, got {actual_hash}")
        expected_rows = subset.get("rows")
        if expected_rows is not None and len(selected) != expected_rows:
            raise GateError(f"Prepared subset row count mismatch: expected {expected_rows}, got {len(selected)}")
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {
        "output": str(output),
        "sha256": sha256_file(output),
        "bytes": output.stat().st_size,
        "rows": len(selected),
        "selection": subset.get("selection"),
        "source_sha256": actual_input_hash,
    }
