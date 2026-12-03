"""Download offline assignment assets locally without importing Modal."""

from __future__ import annotations

import gzip
import time
import urllib.error
import urllib.request
from pathlib import Path

from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_SHARED = REPO_ROOT / "local-shared-data"


def download_file(url: str, dest: Path, max_retries: int = 6) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {dest} already exists ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    for attempt in range(max_retries):
        try:
            print(f"[download] {url} -> {dest}", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "cs336-a4-local-downloader/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as fout:
                total = resp.headers.get("Content-Length")
                total_mb = int(total) / 1e6 if total and total.isdigit() else None
                downloaded = 0
                next_report = 50 * 1024 * 1024
                while chunk := resp.read(1024 * 1024):
                    fout.write(chunk)
                    downloaded += len(chunk)
                    if downloaded >= next_report:
                        if total_mb:
                            print(f"  {dest.name}: {downloaded / 1e6:.1f} / {total_mb:.1f} MB", flush=True)
                        else:
                            print(f"  {dest.name}: {downloaded / 1e6:.1f} MB", flush=True)
                        next_report += 50 * 1024 * 1024
            tmp.rename(dest)
            print(f"[done] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
            return
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            tmp.unlink(missing_ok=True)
            if attempt + 1 == max_retries:
                raise
            wait_s = min(60, 3 * (2**attempt))
            print(f"[retry {attempt + 1}/{max_retries}] {dest.name} failed ({e}); sleeping {wait_s}s...", flush=True)
            time.sleep(wait_s)


def main() -> None:
    LOCAL_SHARED.mkdir(parents=True, exist_ok=True)

    # 1. Paloma C4 100 domains validation set
    download_file(
        "https://huggingface.co/datasets/brunborg/cs336-a4/resolve/main/tokenized_paloma_c4_100_domains_validation.bin",
        LOCAL_SHARED / "tokenized_paloma_c4_100_domains_validation.bin",
    )

    # 2. Sample Common Crawl WARC and WET files from CC-MAIN-2026-12
    for kind, out_name in [("warc", "example.warc.gz"), ("wet", "example.warc.wet.gz")]:
        dest = LOCAL_SHARED / "CC" / out_name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[skip] {dest} already exists ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
            continue
        paths_url = f"https://data.commoncrawl.org/crawl-data/CC-MAIN-2026-12/{kind}.paths.gz"
        print(f"[index] fetching {paths_url}", flush=True)
        with urllib.request.urlopen(paths_url, timeout=60) as r:
            first_path = gzip.decompress(r.read()).decode().splitlines()[0].strip()
        download_file(f"https://data.commoncrawl.org/{first_path}", dest)

    # 3. Pre-trained fastText classifiers
    for rel_path, url in [
        (
            "classifiers/lid.176.bin",
            "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin",
        ),
        (
            "classifiers/dolma_fasttext_hatespeech_jigsaw_model.bin",
            "https://huggingface.co/allenai/dolma-jigsaw-fasttext-bigrams-hatespeech/resolve/main/model.bin",
        ),
        (
            "classifiers/dolma_fasttext_nsfw_jigsaw_model.bin",
            "https://huggingface.co/allenai/dolma-jigsaw-fasttext-bigrams-nsfw/resolve/main/model.bin",
        ),
    ]:
        download_file(url, LOCAL_SHARED / rel_path)

    # 4. Cache GPT-2 tokenizer locally
    tok_dir = LOCAL_SHARED / "gpt2-tokenizer"
    if not (tok_dir / "tokenizer.json").exists():
        print(f"[tokenizer] downloading gpt2 tokenizer to {tok_dir}", flush=True)
        tok = AutoTokenizer.from_pretrained("gpt2")
        tok.save_pretrained(tok_dir)
        print("[done] gpt2 tokenizer saved", flush=True)
    else:
        print(f"[skip] {tok_dir} already exists", flush=True)


if __name__ == "__main__":
    main()
