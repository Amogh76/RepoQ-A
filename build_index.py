# build_index.py (progress + batching)
import os, json, argparse, sys, math
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

parser = argparse.ArgumentParser()
parser.add_argument("--root", required=True, help="Path to the repo to index")
parser.add_argument("--exts", default=".md,.txt,.py,.ts,.tsx,.js,.jsx,.json,.yml,.yaml")
parser.add_argument("--ignore-dirs", default=".git,node_modules,build,dist,.next,.venv,.vscode,.idea,coverage,out,.cache")
parser.add_argument("--chunk", type=int, default=900)
parser.add_argument("--overlap", type=int, default=200)
parser.add_argument("--max-file-bytes", type=int, default=80_000)
parser.add_argument("--limit-files", type=int, default=200)
parser.add_argument("--limit-chunks-total", type=int, default=2000)
parser.add_argument("--batch-size", type=int, default=32, help="embed many chunks at once")
parser.add_argument("--dry-run", action="store_true")
args = parser.parse_args()

ROOT = os.path.abspath(args.root)
EXTS = {e.strip().lower() for e in args.exts.split(",") if e.strip()}
IGNORE = {d.strip() for d in args.ignore_dirs.split(",") if d.strip()}
CHUNK, OVERLAP = args.chunk, args.overlap
MAX_BYTES = args.max_file_bytes
LIMIT_FILES = args.limit_files
LIMIT_CHUNKS = args.limit_chunks_total
BS = max(1, args.batch_size)

def should_ignore(path: str) -> bool:
    parts = set(os.path.normpath(path).split(os.sep))
    return any(d in parts for d in IGNORE)

def iter_files():
    count = 0
    for dp, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in IGNORE]  # prune
        if should_ignore(dp):
            continue
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext not in EXTS:
                continue
            path = os.path.join(dp, f)
            try:
                if os.path.getsize(path) > MAX_BYTES:
                    continue
            except OSError:
                continue
            yield path
            count += 1
            if count >= LIMIT_FILES:
                return

def chunk_text(s: str):
    global CHUNK, OVERLAP  # use parsed values
    # --- safety guards ---
    if CHUNK is None or CHUNK < 1:
        CHUNK = 256
    if OVERLAP is None or OVERLAP < 0:
        OVERLAP = 0
    if OVERLAP >= CHUNK:
        # keep ~30% overlap if user passes a bad value
        OVERLAP = max(0, CHUNK // 3)

    s = s.strip()
    out = []
    i, n = 0, len(s)

    # extra guard to avoid infinite loops on very short strings
    step = max(1, CHUNK - OVERLAP)

    while i < n:
        j = min(n, i + CHUNK)
        out.append(s[i:j])
        i += step  # guaranteed forward progress
    return out


files = list(iter_files())
if args.dry_run:
    print(f"[DRY RUN] Would index {len(files)} files (<= {LIMIT_FILES}). "
          f"exts={sorted(EXTS)}, max_file_bytes={MAX_BYTES}, ignore={sorted(IGNORE)}")
    for p in files[:25]: print(" -", os.path.relpath(p, ROOT))
    if len(files) > 25: print(f" ... (+{len(files)-25} more)")
    sys.exit(0)

print(f"Indexing {len(files)} files from {ROOT}")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# 1) Build a list of (relpath, k, text) for all chunks up to LIMIT_CHUNKS
all_chunks_meta = []
with tqdm(total=len(files), desc="Reading & chunking files", unit="file") as pbar:
    for path in files:
        rel = os.path.relpath(path, ROOT)
        try:
            with open(path, "rb") as fh:
                raw = fh.read()
            txt = raw.decode("utf-8", errors="ignore")
        except Exception:
            pbar.update(1)
            continue
        pieces = chunk_text(txt)
        for k, piece in enumerate(pieces):
            if len(all_chunks_meta) >= LIMIT_CHUNKS:
                break
            all_chunks_meta.append((rel, k, piece))
        pbar.update(1)
        if len(all_chunks_meta) >= LIMIT_CHUNKS:
            break

# 2) Embed in batches with progress bar
texts = [t for (_, _, t) in all_chunks_meta]
embeddings = []
with tqdm(total=len(texts), desc=f"Embedding chunks (bs={BS})", unit="chunk") as pbar:
    for i in range(0, len(texts), BS):
        batch = texts[i:i+BS]
        embs = model.encode(batch, normalize_embeddings=True, show_progress_bar=False)
        embeddings.extend(embs.tolist())
        pbar.update(len(batch))

# 3) Assemble final structure
chunks = []
for (rel, k, piece), emb in zip(all_chunks_meta, embeddings):
    start = max(1, (k * (CHUNK - OVERLAP)) // 80)
    end = start + max(1, len(piece) // 80)
    chunks.append({
        "id": f"{rel}::{k}",
        "file": rel,
        "start": start,
        "end": end,
        "text": piece,
        "embedding": emb
    })

out = {
    "repo": os.path.basename(ROOT),
    "createdAt": __import__("datetime").datetime.utcnow().isoformat() + "Z",
    "chunks": chunks
}

os.makedirs("public", exist_ok=True)
with open("public/index.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False)

print(f"✅ Wrote public/index.json with {len(chunks)} chunks from {ROOT}")
