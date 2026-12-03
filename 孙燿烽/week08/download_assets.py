"""下载 LCQMC（C-MTEB 镜像的 parquet）与四个基模，按 config.json 锁定的 revision 逐文件下载。

首次运行把每个文件的 SHA256 写进 assets_manifest.json，之后的运行按同一份清单校验。
只调用 resolve（文件下载）接口、不调用 repo API：hf-mirror 的 API 有共享限流，经常返回 429。
"""

import argparse
import os
import time

from common import ROOT, config, file_sha256, read_json, write_json

MANIFEST = ROOT / "assets_manifest.json"


def fetch(repo_id, filename, revision, local_dir, repo_type):
    from huggingface_hub import hf_hub_download
    for attempt in range(8):
        try:
            return hf_hub_download(repo_id, filename, revision=revision, repo_type=repo_type,
                                   local_dir=local_dir)
        except Exception as exc:  # 镜像限流 / 网络抖动：退避重试
            if attempt == 7:
                raise
            wait = 3 * (attempt + 1)
            print(f"  retry {filename} in {wait}s ({type(exc).__name__})", flush=True)
            time.sleep(wait)


def check(entry, key, local_dir, files):
    checksums = {f: file_sha256(local_dir / f) for f in files}
    expected = entry.get("files_sha256")
    if expected is not None and checksums != expected:
        raise ValueError(f"{key}: 文件 SHA256 与 assets_manifest.json 锁定版本不一致")
    entry["files_sha256"] = checksums


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-only", action="store_true")
    parser.add_argument("--models", nargs="*", help="只下载这些基模（默认全部）")
    args = parser.parse_args()
    cfg = config()
    os.environ.setdefault("HF_ENDPOINT", cfg["hf_endpoint"])
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    manifest = read_json(MANIFEST) if MANIFEST.exists() else {}

    ds = cfg["dataset"]
    local = ROOT / ".cache" / "lcqmc"
    print(f"Downloading {ds['repo_id']}@{ds['revision'][:8]}", flush=True)
    for name in ds["files"].values():
        fetch(ds["repo_id"], name, ds["revision"], local, "dataset")
    entry = manifest.setdefault("dataset", {})
    entry.update({"repo_id": ds["repo_id"], "revision": ds["revision"],
                  "endpoint": os.environ["HF_ENDPOINT"]})
    check(entry, ds["repo_id"], local, sorted(ds["files"].values()))
    write_json(MANIFEST, manifest)

    if not args.data_only:
        keys = args.models or list(cfg["models"])
        for key in keys:
            m = cfg["models"][key]
            local = ROOT / ".cache" / "models" / m["repo_id"].split("/")[-1]
            print(f"Downloading {m['repo_id']}@{m['revision'][:8]}", flush=True)
            for name in m["files"]:
                fetch(m["repo_id"], name, m["revision"], local, "model")
            entry = manifest.setdefault("models", {}).setdefault(m["repo_id"], {})
            entry.update({"revision": m["revision"], "endpoint": os.environ["HF_ENDPOINT"]})
            check(entry, m["repo_id"], local, m["files"])
            write_json(MANIFEST, manifest)
    print("Assets ready; SHA256 saved in assets_manifest.json", flush=True)


if __name__ == "__main__":
    main()
