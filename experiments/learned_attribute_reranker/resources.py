"""分别导出图片、prepared、缓存、训练目录并校验 SHA256；不包含冻结模型检查点。"""
from __future__ import annotations
import argparse
import json
import shutil
import stat
import zipfile
from pathlib import Path, PurePosixPath
from .data_interface import sha256_file, cache_file_map, cache_directory

FORMAT = "reranker_resources_v1"


def ensure_disk_space(path, required_bytes, *, operation="资源操作", reserve_bytes=64 * 1024**2):
    probe = Path(path).resolve()
    while not probe.exists():
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    needed = int(required_bytes) + int(reserve_bytes)
    if free < needed:
        raise OSError(f"{operation}磁盘空间不足：目标 {path}，预计需 {needed / 1024**3:.3f} GiB"
                      f"（含安全余量），可用 {free / 1024**3:.3f} GiB；不会重建冻结模型缓存。")
    return {"free_bytes": free, "required_bytes": needed}


def cleanup_owned_temporary(path, expected):
    """只清理本次调用创建、且解析后仍为预期位置的临时文件/目录。"""
    path, expected = Path(path), Path(expected).resolve()
    if path.resolve() != expected or path.is_symlink() or expected == expected.parent:
        raise ValueError("拒绝清理非预期临时路径")
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def _assert_same_payload(left, right):
    import torch
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0, equal_nan=True)
    elif isinstance(left, dict):
        if left.keys() != right.keys():
            raise ValueError("压紧改变 payload 键")
        for key in left:
            _assert_same_payload(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        if type(left) is not type(right) or len(left) != len(right):
            raise ValueError("压紧改变序列")
        for a, b in zip(left, right):
            _assert_same_payload(a, b)
    elif left != right:
        raise ValueError("压紧改变非张量元数据")


def compact_cache_file(path, *, destination=None, in_place=False):
    """逐文件压紧并重新加载核对数值，临时空间只需紧凑分片大小；不调用模型。"""
    import torch
    from .data_interface import compact_tensor_payload, tensor_payload_bytes
    source = Path(path).resolve()
    target = source if in_place else Path(destination).resolve() if destination else None
    if target is None or (not in_place and target.exists()):
        raise ValueError("须显式 in_place=True 或指定不存在的 destination")
    if not in_place and target == source:
        raise ValueError("覆盖源文件必须显式 in_place=True")
    original = torch.load(source, map_location="cpu", weights_only=False)
    compact = compact_tensor_payload(original)
    target.parent.mkdir(parents=True, exist_ok=True)
    ensure_disk_space(target.parent, tensor_payload_bytes(compact) + 1024**2, operation="紧凑分片迁移")
    temporary = target.with_name(target.name + ".compacting")
    if temporary.exists():
        raise FileExistsError(temporary)
    before_size, before_hash = source.stat().st_size, sha256_file(source)
    try:
        torch.save(compact, temporary)
        _assert_same_payload(original, torch.load(temporary, map_location="cpu", weights_only=False))
        temporary.replace(target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return {"source": str(source), "target": str(target), "before_bytes": before_size,
            "after_bytes": target.stat().st_size, "before_sha256": before_hash,
            "after_sha256": sha256_file(target), "tensor_values_verified_equal": True}


def export_resources(source, archive, *, kind):
    source, archive = Path(source).resolve(), Path(archive).resolve()
    if kind not in {"images", "prepared", "cache", "training", "experiment"}:
        raise ValueError("kind 只能是 images/prepared/cache/training/experiment")
    if not source.is_dir() or not any(source.iterdir()):
        raise FileNotFoundError(f"资源目录不存在或为空：{source}")
    if source == archive or source in archive.parents or archive.exists():
        raise FileExistsError("归档必须位于源目录之外且不能覆盖已有归档")
    if kind == "cache":
        from .training import CachedQueryDataset
        for split in ("train", "validation", "test"):
            CachedQueryDataset(source, split)
        if not list(cache_directory(source, "gallery").glob("part-*.pt")):
            raise FileNotFoundError("缓存缺少 gallery，不能导出为空缓存")
    if kind == "training" and not all((source / name).is_file() for name in ("best.pt", "last.pt", "training.jsonl", "evaluation.json")):
        raise FileNotFoundError("训练资源必须包含 best/last、日志和评价结果")
    files = []
    file_map = cache_file_map(source) if kind == "cache" else {
        p.relative_to(source).as_posix(): p for p in source.rglob("*") if p.is_file()}
    for relative, path in sorted(file_map.items()):
        if path.is_symlink():
            raise ValueError(f"不接受资源符号链接：{path}")
        if path.is_file():
            if path.stat().st_size > 1024**3 and path.suffix in {".pt", ".pth", ".ckpt"}:
                raise ValueError("禁止重复打包大型冻结模型检查点，请缩小资源目录")
            if relative == "resource_manifest.json":
                continue  # 导入 envelope 不重复打包；为当前文件重新生成完整性清单。
            files.append({"path": relative, "size": path.stat().st_size, "sha256": sha256_file(path)})
    manifest = {"format": FORMAT, "kind": kind, "original_root": str(source), "files": files}
    archive.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive.with_suffix(archive.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"存在旧临时归档，请先检查：{temporary}")
    ensure_disk_space(archive.parent, sum(row["size"] for row in files) + 1024**2, operation="ZIP 导出")
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as bundle:
            bundle.writestr("resource_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
            for record in files:
                bundle.write(file_map[record["path"]], record["path"])
        temporary.replace(archive)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    archive.with_suffix(archive.suffix + ".sha256").write_text(sha256_file(archive), encoding="ascii")
    return manifest


def _safe_relative(value):
    path = PurePosixPath(value)
    if not value or path.as_posix() != value or path.is_absolute() or ".." in path.parts or "\\" in value or ":" in value:
        raise ValueError(f"非法归档路径：{value}")
    return path


def verify_resources(root):
    root = Path(root).resolve()
    manifest = json.loads((root / "resource_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT:
        raise ValueError("不支持的资源格式版本")
    expected = set()
    for record in manifest["files"]:
        relative = _safe_relative(record["path"])
        if str(relative) in expected:
            raise ValueError("归档清单路径重复")
        expected.add(str(relative))
        path = root / str(relative)
        if not path.is_file() or path.is_symlink() or path.stat().st_size != record["size"] or sha256_file(path) != record["sha256"]:
            raise ValueError(f"资源完整性校验失败：{relative}")
    return manifest


def _import_resources(archive, destination, *, expected_sha256=None):
    archive, destination = Path(archive), Path(destination).resolve()
    if not archive.is_file():
        raise FileNotFoundError(archive)
    checksum = archive.with_suffix(archive.suffix + ".sha256")
    expected_sha256 = expected_sha256 or (checksum.read_text(encoding="ascii").strip() if checksum.exists() else None)
    if expected_sha256 and sha256_file(archive) != expected_sha256:
        raise ValueError("归档 SHA256 不匹配")
    if destination.exists():
        raise FileExistsError("恢复需要全新目录，不覆盖现有缓存")
    staging = destination.with_name(destination.name + ".importing")
    if staging.exists():
        raise FileExistsError(f"存在未完成恢复目录，请先检查：{staging}")
    with zipfile.ZipFile(archive) as bundle:
        manifest = json.loads(bundle.read("resource_manifest.json"))
        if manifest.get("format") != FORMAT:
            raise ValueError("资源格式版本不兼容")
        names = bundle.namelist()
        if len(names) != len(set(names)):
            raise ValueError("归档含重复路径")
        allowed = {record["path"] for record in manifest["files"]} | {"resource_manifest.json"}
        if set(names) != allowed:
            raise ValueError("归档文件与清单不一致")
        for info in bundle.infolist():
            _safe_relative(info.filename)
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError("拒绝归档符号链接")
        staging.mkdir(parents=True)
        for name in names:
            target = staging / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(name) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    verify_resources(staging)
    if manifest["kind"] == "cache":
        from .training import CachedQueryDataset
        metadata = json.loads((staging / "metadata.json").read_text(encoding="utf-8"))
        version = metadata.get("cache_format_version", 1)
        if version not in (1, 2):
            raise ValueError(f"不支持缓存版本：{version}")
        for split in ("train", "validation", "test"):
            CachedQueryDataset(staging, split)
    staging.replace(destination)
    return manifest


def import_resources(archive, destination, *, expected_sha256=None):
    destination = Path(destination).resolve()
    staging = destination.with_name(destination.name + ".importing")
    if destination.exists() or staging.exists():
        raise FileExistsError("目标或旧临时恢复目录已存在；不覆盖或清理历史数据")
    with zipfile.ZipFile(archive) as bundle:
        ensure_disk_space(destination.parent, sum(info.file_size for info in bundle.infolist()), operation="ZIP 恢复")
    try:
        return _import_resources(archive, destination, expected_sha256=expected_sha256)
    except BaseException:
        cleanup_owned_temporary(staging, staging)
        raise


def relocate_config(config, replacements):
    """仅返回新的配置；不改写已校验缓存 metadata、ID、split 或输入张量。"""
    if isinstance(config, dict):
        return {key: relocate_config(value, replacements) for key, value in config.items()}
    if isinstance(config, list):
        return [relocate_config(value, replacements) for value in config]
    if isinstance(config, str):
        for old, new in sorted(replacements.items(), key=lambda pair: -len(pair[0])):
            old = old.rstrip("/\\")
            if config == old or config.startswith(old + "/") or config.startswith(old + "\\"):
                return new.rstrip("/\\") + config[len(old):].replace("\\", "/")
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export")
    export.add_argument("--source", required=True)
    export.add_argument("--archive", required=True)
    export.add_argument("--kind", required=True, choices=("images", "prepared", "cache", "training", "experiment"))
    restore = sub.add_parser("import")
    restore.add_argument("--archive", required=True)
    restore.add_argument("--destination", required=True)
    restore.add_argument("--sha256")
    verify = sub.add_parser("verify")
    verify.add_argument("--root", required=True)
    relocate = sub.add_parser("relocate")
    relocate.add_argument("--config", required=True)
    relocate.add_argument("--replacements", required=True, help='JSON，如 {"/kaggle/working/old":"/kaggle/input/restored"}')
    relocate.add_argument("--output", required=True)
    compact = sub.add_parser("compact")
    compact.add_argument("--cache", required=True)
    compact.add_argument("--groups", nargs="+", default=["gallery"])
    compact.add_argument("--in-place", action="store_true", help="显式原地逐分片压紧；通过数值验证才替换")
    compact.add_argument("--output", required=True, help="独立目录，保存压紧文件或原地操作 receipt")
    args = parser.parse_args()
    if args.command == "export":
        result = export_resources(args.source, args.archive, kind=args.kind)
    elif args.command == "import":
        result = import_resources(args.archive, args.destination, expected_sha256=args.sha256)
    elif args.command == "verify":
        result = verify_resources(args.root)
    elif args.command == "compact":
        if args.in_place and (Path(args.cache) / "shared_groups.json").exists():
            raise ValueError("共享缓存不原地压紧源；请显式选择源缓存或另存独立分片")
        output = Path(args.output).resolve()
        if output.exists():
            raise FileExistsError(output)
        paths = []
        for group in args.groups:
            if group not in {"gallery", "model_inputs", "mapping", "supervision", "query_features"}:
                raise ValueError("非法缓存分组")
            paths.extend(sorted((Path(args.cache) / group).glob("part-*.pt")))
        if not paths:
            raise FileNotFoundError("未发现缓存分片；不创建空缓存")
        output.mkdir(parents=True)
        records = []
        try:
            for path in paths:
                records.append(compact_cache_file(path, in_place=args.in_place,
                               destination=output / path.parent.name / path.name))
        finally:
            (output / "compaction_receipt.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        result = {"kind": "compact", "files": records}
    else:
        if Path(args.output).exists():
            raise FileExistsError(args.output)
        result = relocate_config(json.loads(Path(args.config).read_text(encoding="utf-8")), json.loads(args.replacements))
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"command": args.command, "kind": result.get("kind"), "file_count": len(result.get("files", []))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
