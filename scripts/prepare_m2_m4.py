"""Cache the retrieval checkpoints M2 and M4 need, at their pinned revisions.

prepare_baselines.py downloads the generator and the NLTK resources, but not the
encoder or the cross-encoder, so on a cluster whose compute nodes have no network
access the retrieval stage would fail there instead of here. Run this once on a
network-enabled node, sharing HF_HOME with the compute node.

The chunker resolves the encoder's default tokenizer independently of the pinned
revision, so that cache entry is populated too; without it an offline run fails
on a second, differently keyed lookup of the same model.
"""

import sys
from pathlib import Path

from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

# Python puts this script's own directory on sys.path, not the repository
# root, so the project modules below are not importable without this. Mirrors
# scripts/run_calibration.py, which needs it for the same reason.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import corpus
from retrievers.rerank import MODEL as RERANKER

BGE_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
RERANKER_REVISION = "2cfc18c9415c912f9d8155881c133215df768a70"


def main() -> int:
    AutoTokenizer.from_pretrained(corpus.TOKENIZER, revision=BGE_REVISION)
    AutoTokenizer.from_pretrained(corpus.TOKENIZER)
    AutoModel.from_pretrained(corpus.TOKENIZER, revision=BGE_REVISION)
    print(f"cached {corpus.TOKENIZER} at {BGE_REVISION}")

    AutoTokenizer.from_pretrained(RERANKER, revision=RERANKER_REVISION)
    AutoModelForSequenceClassification.from_pretrained(RERANKER, revision=RERANKER_REVISION)
    print(f"cached {RERANKER} at {RERANKER_REVISION}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
