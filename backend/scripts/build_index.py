"""Build the FAISS index from the source documents.

    cd backend && python -m scripts.build_index [--embedding-model NAME] [--data-dir PATH]

Use --embedding-model local-hash-v1 for a download-free development index.
"""
import argparse
import sys
from pathlib import Path

from app.config import get_settings
from app.rag.embeddings import get_embedder
from app.rag.ingestion import build_index


def main(argv: list[str] | None = None) -> int:
    s = get_settings()
    ap = argparse.ArgumentParser(description="Build the TravelSathi FAISS index")
    ap.add_argument("--data-dir", type=Path, default=s.data_dir)
    ap.add_argument("--embedding-model", default=s.embedding_model)
    ap.add_argument("--chunk-size", type=int, default=s.chunk_size)
    ap.add_argument("--chunk-overlap", type=int, default=s.chunk_overlap)
    args = ap.parse_args(argv)

    embedder = get_embedder(args.embedding_model)
    r = build_index(args.data_dir, embedder, args.chunk_size, args.chunk_overlap)

    print(f"Embedding model : {r.embedding_model} (dim {r.dim})")
    print(f"Documents loaded: {r.documents_loaded}   pages/sections: {r.pages}")
    print(f"Chunks          : {r.chunks_created} created, {r.chunks_indexed} indexed, "
          f"{r.duplicates_removed} duplicates removed")
    print(f"Index version   : {r.index_version}   ({r.seconds}s)")
    for item in r.failed:
        print(f"FAILED  {item['file']}: {item['reason']}")
    for item in r.skipped:
        print(f"SKIPPED {item['file']}: {item['reason']}")
    print(f"Report written to {args.data_dir / 'index' / 'ingestion_report.json'}")
    return 1 if r.documents_loaded == 0 else 0


if __name__ == "__main__":
    sys.exit(main())
