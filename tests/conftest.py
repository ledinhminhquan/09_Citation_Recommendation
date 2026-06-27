"""Shared pytest fixtures. Tests are CPU-only and never download models/data:
they use the built-in seed corpus + the BM25 / TF-IDF prefetch + identity reranker.
"""

from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True, scope="session")
def _artifacts_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("citerec_artifacts")
    os.environ["CITEREC_ARTIFACTS_DIR"] = str(d)
    os.environ.setdefault("CITEREC_LOG_LEVEL", "WARNING")
    # never reach the network in tests
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    yield


@pytest.fixture
def cfg():
    from citerec.config import AppConfig
    c = AppConfig()
    c.data.use_hf_corpus = False        # offline: built-in seed corpus (+ citation graph)
    c.data.use_hf_cite = False
    return c
