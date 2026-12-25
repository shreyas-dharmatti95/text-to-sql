"""
export_train_bundle.py — turn the ~40 GB BIRD train download into a ~few-hundred-MB bundle
that the whole pipeline (steps 01–14 with --split train) can run on, on a laptop.

Runs where there's disk and bandwidth (Google Colab, the IISc cluster), NOT on the Mac.

What the pipeline needs from the SQLite files is only the VALUE CACHE (step 07's
values_train.pkl). Everything else is small JSON/CSV. So, one database at a time:

    download train.zip ──► unpack the small files + the inner train_databases.zip ──► delete train.zip
    for each of the 69 databases:
        unpack <db>.sqlite ──► read ≤10k distinct values per column ──► save part ──► delete <db>.sqlite
    merge the parts ──► values_train.pkl
    pack train.json, train_tables.json, description CSVs, values_train.pkl ──► bird_train_bundle.tar.gz

Peak disk ≈ inner zip + the biggest single database, instead of zip + all 40 GB unpacked.
Each finished database is saved to --out immediately (Google Drive on Colab), so if the session
dies, re-running the same command skips what's done (only the download is repeated).

Run (from the project folder):
    python export_train_bundle.py --out /content/drive/MyDrive/text-to-sql-train     # Colab
    python export_train_bundle.py --out ~/bird_bundle                                 # cluster
    python export_train_bundle.py --zip /path/to/train.zip --out ...                  # already downloaded

On the Mac afterwards:
    tar xzf bird_train_bundle.tar.gz -C ~/Desktop/text-to-sql
    → data/bird/train/{train.json, train_tables.json, train_databases/<db>/database_description/*.csv}
    → outputs/data/values_train.pkl
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import config

DEFAULT_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip"
SPLIT = "train"
GB = 1024 ** 3


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / GB


def junk(name: str) -> bool:
    return "__MACOSX" in name or Path(name).name.startswith("._")


# ---------------------------------------------------------------------------
# 1. Download (resumable)
# ---------------------------------------------------------------------------
def download(url: str, dest: Path):
    if dest.exists() and zipfile.is_zipfile(dest):
        log(f"✓ {dest.name} already downloaded ({dest.stat().st_size / GB:.1f} GB)")
        return
    log(f"⬇  downloading {url}\n   → {dest}   (free disk {free_gb(dest.parent):.0f} GB)")
    t0 = time.time()
    tool = ["wget", "-c", "-q", "--show-progress", "-O", str(dest), url] if shutil.which("wget") else \
           ["curl", "-L", "--fail", "-C", "-", "-o", str(dest), url]
    subprocess.run(tool, check=True)
    log(f"✓ downloaded {dest.stat().st_size / GB:.1f} GB in {(time.time() - t0) / 60:.1f} min")


# ---------------------------------------------------------------------------
# 2. Small files + the inner zip out of the outer zip
# ---------------------------------------------------------------------------
def unpack_outer(outer: Path, dest: Path) -> Path:
    """Extract everything except database folders; return the zip that holds the databases."""
    with zipfile.ZipFile(outer) as z:
        names = [n for n in z.namelist() if not junk(n)]
        inner = [n for n in names if n.endswith(f"{SPLIT}_databases.zip")]
        if not inner:
            # Some mirrors ship the databases directly inside the outer zip: use it as the db zip
            log("  (no inner train_databases.zip: databases are directly in the outer zip)")
            for n in names:
                if not n.endswith("/") and f"{SPLIT}_databases/" not in n:
                    z.extract(n, dest)
            return outer
        for n in names:
            if not n.endswith("/") and f"{SPLIT}_databases/" not in n:
                log(f"  extracting {n} ({z.getinfo(n).file_size / 1e6:,.1f} MB)")
                z.extract(n, dest)
    inner_path = dest / inner[0]
    log(f"✓ unpacked {outer.name}; inner zip {inner_path.stat().st_size / GB:.1f} GB")
    return inner_path


def db_members(db_zip: Path) -> dict[str, dict]:
    """{db_id: {"sqlite": member, "other": [members]}} from the databases zip."""
    out = {}
    with zipfile.ZipFile(db_zip) as z:
        for info in z.infolist():
            n = info.filename
            if junk(n) or n.endswith("/"):
                continue
            parts = Path(n).parts
            if f"{SPLIT}_databases" not in parts:
                continue
            i = parts.index(f"{SPLIT}_databases")
            if len(parts) < i + 3:          # need train_databases/<db>/<file>
                continue
            db = parts[i + 1]
            if db == f"{SPLIT}_databases":  # nested train_databases/train_databases/<db>
                if len(parts) < i + 4:
                    continue
                db = parts[i + 2]
            d = out.setdefault(db, {"sqlite": None, "sqlite_size": 0, "other": []})
            if n.endswith(".sqlite"):
                d["sqlite"], d["sqlite_size"] = n, info.file_size
            else:
                d["other"].append(n)
    return out


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="where parts + the final bundle go (e.g. a Google Drive folder)")
    ap.add_argument("--url", default=DEFAULT_URL, help="BIRD train.zip URL")
    ap.add_argument("--zip", default=None, help="use an already-downloaded train.zip instead of downloading")
    ap.add_argument("--margin-gb", type=float, default=2.0, help="stop if free disk would drop below this")
    ap.add_argument("--limit", type=int, default=None, help="only process N databases (for a quick test)")
    args = ap.parse_args()

    out = Path(os.path.expanduser(args.out))
    parts_dir = out / "values_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    data = config.DATA_DIR / SPLIT          # data/bird/train
    data.mkdir(parents=True, exist_ok=True)
    log(f"project: {config.ROOT}\n   data → {data}\n   out  → {out}\n   free disk here: "
        f"{free_gb(data):.0f} GB")

    # ---- 1–2. get the databases zip ---------------------------------------------------
    existing_inner = [p for p in data.rglob(f"{SPLIT}_databases.zip") if not junk(str(p))]
    if existing_inner and zipfile.is_zipfile(existing_inner[0]) and \
            list(data.rglob(f"{SPLIT}.json")) and list(data.rglob(f"{SPLIT}_tables.json")):
        db_zip = existing_inner[0]
        log(f"✓ reusing {db_zip}")
    else:
        outer = Path(args.zip) if args.zip else data / f"{SPLIT}.zip"
        if not args.zip:
            download(args.url, outer)
        db_zip = unpack_outer(outer, data)
        if db_zip != outer and not args.zip:
            outer.unlink()
            log(f"🗑  deleted {outer.name} (free disk now {free_gb(data):.0f} GB)")

    # ---- 3. per database: unpack → read values → save part → delete ---------------------
    members = db_members(db_zip)
    log(f"{len(members)} databases in {db_zip.name}")
    with zipfile.ZipFile(db_zip) as z:                       # description CSVs etc. are small: all at once
        for d in members.values():
            for n in d["other"]:
                z.extract(n, db_zip.parent)

    sys.path.insert(0, str(config.ROOT))
    from common import load_schemas                          # needs train.json/_tables.json/_databases/ in place
    from value_index import read_database_values
    schemas = load_schemas(SPLIT, with_descriptions=False)
    missing_in_zip = sorted(set(schemas) - set(members))
    if missing_in_zip:
        log(f"⚠ in train_tables.json but not in the zip: {missing_in_zip}")

    todo = sorted(db for db in schemas if db in members)[: args.limit]
    total_gb = sum(members[d]["sqlite_size"] for d in todo) / GB
    log(f"databases to process: {len(todo)} ({total_gb:.1f} GB of SQLite); "
        f"already done: {sum((parts_dir / f'{d}.pkl').exists() for d in todo)}")
    t_all = time.time()
    with zipfile.ZipFile(db_zip) as z:
        for i, db in enumerate(todo, 1):
            part = parts_dir / f"{db}.pkl"
            if part.exists():
                continue
            m = members[db]
            if m["sqlite"] is None:
                log(f"⚠ [{i}/{len(todo)}] {db}: no .sqlite in the zip, skipped")
                continue
            need = m["sqlite_size"] / GB + args.margin_gb
            if free_gb(data) < need:
                log(f"✋ stopping: {db} needs {need:.1f} GB, only {free_gb(data):.1f} GB free. "
                    "Free some space and re-run; finished databases are kept.")
                sys.exit(1)
            t0 = time.time()
            path = Path(z.extract(m["sqlite"], db_zip.parent))
            schema = schemas[db]
            if schema.db_path.resolve() != path.resolve():   # zip layout differs from the expected path
                schema.db_path = path
            vals = read_database_values(schema)
            tmp = part.with_suffix(".tmp")                   # write-then-rename: a crash never leaves half a part
            tmp.write_bytes(pickle.dumps(vals))
            tmp.replace(part)
            path.unlink()
            n_trunc = sum(cv.truncated for cv in vals.values())
            log(f"✓ [{i}/{len(todo)}] {db:32s} {m['sqlite_size'] / GB:5.2f} GB  {len(schema.columns):4d} cols "
                f"({n_trunc} capped at 10k)  {time.time() - t0:6.1f}s   part {part.stat().st_size / 1e6:6.1f} MB"
                f"   free {free_gb(data):.0f} GB")
    log(f"value reading done in {(time.time() - t_all) / 60:.1f} min")

    # ---- 4. merge parts → values_train.pkl ------------------------------------------------
    values = {}
    for db in sorted(schemas):
        p = parts_dir / f"{db}.pkl"
        if p.exists():
            values[db] = pickle.loads(p.read_bytes())
    missing = sorted(set(schemas) - set(values))
    cache = config.TABLE_DIR / f"values_{SPLIT}.pkl"
    cache.write_bytes(pickle.dumps(values))
    log(f"✓ {cache.relative_to(config.ROOT)}: {len(values)} databases, "
        f"{sum(len(v) for v in values.values()):,} columns, {cache.stat().st_size / 1e6:.0f} MB"
        + (f"   ⚠ missing {missing}" if missing else ""))

    # ---- 5. bundle --------------------------------------------------------------------------
    q = json.loads(next(data.rglob(f"{SPLIT}.json")).read_text())
    files = [p for p in data.rglob("*") if p.is_file() and not junk(str(p))
             and p.suffix.lower() in (".json", ".csv", ".sql")]
    files.append(cache)
    manifest = {"split": SPLIT, "databases": len(values), "missing_databases": missing,
                "questions": len(q), "created": time.strftime("%Y-%m-%d %H:%M"),
                "max_distinct_per_column": 10_000}
    (config.TABLE_DIR / "train_bundle_manifest.json").write_text(json.dumps(manifest, indent=2))
    files.append(config.TABLE_DIR / "train_bundle_manifest.json")
    bundle = out / "bird_train_bundle.tar.gz"
    with tarfile.open(bundle, "w:gz") as tar:
        for f in files:
            tar.add(f, arcname=str(f.relative_to(config.ROOT)))
    log(f"✅ bundle: {bundle}  ({bundle.stat().st_size / 1e6:.0f} MB, {len(files)} files)\n"
        f"   {manifest}\n"
        f"   On the Mac:  tar xzf bird_train_bundle.tar.gz -C ~/Desktop/text-to-sql")


if __name__ == "__main__":
    main()
