"""Copy a pool's tool source into the pool without importing or executing it.

Run on an offline pool or a delivery copy::

    python -m ouroboros_mcp.portable_pool /path/to/.sea/my_pool

``--copy-only`` adds verified source files but leaves the registry untouched.
Only Python source and statically imported, same-directory private helpers are
copied. Credentials, environment files, model caches and runtime dependencies
are never copied or installed by this command.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import tempfile
import tokenize
from typing import Any


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _private_helpers(source: Path, data: bytes) -> tuple[list[Path], list[dict[str, Any]]]:
    """Find local helper imports without importing a possibly untrusted tool."""
    encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
    tree = ast.parse(data.decode(encoding), filename=str(source))
    helpers: set[Path] = set()
    warnings: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module] if node.module else [alias.name for alias in node.names]
        for name in names:
            root = name.split(".", 1)[0]
            local = source.parent / f"{root}.py"
            if root.startswith("_") and local.is_file():
                # A helper symlink must not silently pull source from elsewhere.
                if local.is_symlink():
                    raise ValueError(f"helper must be a regular source file: {local}")
                helpers.add(local.resolve())
            elif local.is_file() and local.resolve() != source:
                warnings.append({"file": source.name, "line": node.lineno,
                                 "kind": "local_public_import", "module": name})
            if root in {"ouroboros", "ouroboros_mcp"}:
                warnings.append({"file": source.name, "line": node.lineno,
                                 "kind": "server_package_import", "module": name})
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Report locations, not literal values, which may contain secrets.
            value = node.value.strip()
            if ("/mnt/" in value or "/home/" in value or "/Users/" in value
                    or str(source.parent) in value):
                warnings.append({"file": source.name, "line": node.lineno,
                                 "kind": "host_path_reference"})
    return sorted(helpers), warnings


def _write_source(target: Path, data: bytes) -> bool:
    """Publish a verified file, refusing to overwrite an unrelated source file."""
    if target.is_symlink():
        raise ValueError(f"destination must not be a symlink: {target}")
    if target.exists():
        if target.read_bytes() != data:
            raise ValueError(f"different source already exists at {target}")
        return False
    fd, temporary = tempfile.mkstemp(prefix=".portable-", suffix=".py", dir=target.parent)
    temp_path = Path(temporary)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if _sha256(temp_path.read_bytes()) != _sha256(data):
            raise OSError(f"source copy verification failed: {target}")
        # link() creates the final name atomically and cannot clobber another
        # preparer's file between the existence check and publication.
        try:
            os.link(temp_path, target)
        except FileExistsError:
            if target.is_symlink() or target.read_bytes() != data:
                raise ValueError(f"destination changed while copying: {target}") from None
        target.chmod(0o644)
    finally:
        temp_path.unlink(missing_ok=True)
    if _sha256(target.read_bytes()) != _sha256(data):
        raise OSError(f"source copy verification failed: {target}")
    return True


def _write_registry(path: Path, original: bytes, updated: bytes) -> None:
    """Replace the registry atomically, preserving its existing permissions."""
    if path.is_symlink():
        raise ValueError(f"registry must not be a symlink: {path}")
    mode = stat.S_IMODE(path.stat().st_mode)
    fd, temporary = tempfile.mkstemp(prefix=".portable-registry-", suffix=".json", dir=path.parent)
    temp_path = Path(temporary)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(updated)
            handle.flush()
            os.fsync(handle.fileno())
        temp_path.chmod(mode)
        if path.read_bytes() != original:
            raise RuntimeError("registry changed during preparation; retry on an offline copy")
        os.replace(temp_path, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temp_path.unlink(missing_ok=True)


def prepare_pool(pool_dir: str | Path, *, copy_only: bool = False) -> dict[str, Any]:
    """Make tool code paths relative to ``<pool>/tools`` on an offline pool.

    Existing tool source is copied byte for byte. Conflicting basenames and
    missing source files fail before registry replacement. The registry keeps
    every field except the normalized ``code_path`` values. No Qdrant client,
    server imports, service calls or tool execution are involved.
    """
    pool = Path(pool_dir).expanduser().resolve()
    tools_dir = pool / "tools"
    registry = tools_dir / "registry.json"
    if registry.is_symlink():
        raise ValueError(f"registry must not be a symlink: {registry}")
    original = registry.read_bytes()
    document = json.loads(original)
    if not isinstance(document, dict) or not isinstance(document.get("tools"), list):
        raise ValueError("registry must be an object with a tools list")
    code_dir = tools_dir / "code"
    if code_dir.is_symlink():
        raise ValueError(f"code directory must not be a symlink: {code_dir}")

    files: dict[Path, bytes] = {}
    warnings: list[dict[str, Any]] = []
    tool_paths: dict[str, str] = {}
    visited: set[Path] = set()

    def collect(source: Path) -> None:
        if source in visited:
            return
        visited.add(source)
        if source.suffix != ".py" or not source.is_file():
            raise ValueError(f"tool source must be an existing Python file: {source}")
        data = source.read_bytes()
        target = code_dir / source.name
        previous = files.get(target)
        if previous is not None and previous != data:
            raise ValueError(f"tool sources have conflicting basenames: {source.name}")
        if target.is_symlink() or (target.exists() and target.read_bytes() != data):
            raise ValueError(f"different source already exists at {target}")
        files[target] = data
        helpers, source_warnings = _private_helpers(source, data)
        warnings.extend(source_warnings)
        for helper in helpers:
            collect(helper)

    for row in document["tools"]:
        if not isinstance(row, dict):
            raise ValueError("each registry tool must be an object")
        code_path = row.get("code_path")
        if not code_path:
            continue
        if not isinstance(code_path, str):
            raise ValueError("tool code_path must be a string or null")
        source = Path(code_path).expanduser()
        if not source.is_absolute():
            source = tools_dir / source
        source = source.resolve(strict=True)
        collect(source)
        relative = (Path("code") / source.name).as_posix()
        row["code_path"] = relative
        tool_paths[str(row.get("name") or row.get("id") or source.stem)] = relative

    code_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for target, data in sorted(files.items()):
        created = _write_source(target, data)
        copied.append({"path": target.relative_to(tools_dir).as_posix(),
                       "sha256": _sha256(data), "copied": created})
    updated = (json.dumps(document, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    changed = any(row.get("code_path") != old.get("code_path")
                  for row, old in zip(document["tools"], json.loads(original)["tools"]))
    if changed and not copy_only:
        _write_registry(registry, original, updated)
    return {"pool": str(pool), "copy_only": copy_only,
            "registry_updated": changed and not copy_only,
            "registry_sha256_before": _sha256(original),
            "registry_sha256_after": _sha256(registry.read_bytes()),
            "tools": tool_paths, "files": copied, "warnings": warnings}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool_dir", type=Path, help="pool directory containing tools/registry.json")
    parser.add_argument("--copy-only", action="store_true",
                        help="copy and verify source without modifying registry.json")
    args = parser.parse_args()
    try:
        report = prepare_pool(args.pool_dir, copy_only=args.copy_only)
    except (OSError, ValueError, SyntaxError, RuntimeError) as exc:
        parser.exit(1, f"pool preparation failed: {exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
