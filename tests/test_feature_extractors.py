from importlib.util import find_spec
from pathlib import Path

import asreview as asr
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg  # noqa: F401  (makes sp.linalg available)
from dummy_feature_extractors import (DOC2VEC_TEST_CASES, HF_BAD_TEST_CASES,
                                      HF_TEST_CASES, ST_BAD_TEST_CASES,
                                      ST_TEST_CASES, SmallHFEmbedderFE,
                                      SmallSentenceTransformerFE)

from asreviewcontrib.dory.feature_extractors import doc2vec
from asreviewcontrib.dory.feature_extractors.doc2vec import Doc2Vec
from asreviewcontrib.dory.feature_extractors.huggingface_embeddings import HFEmbedder
from asreviewcontrib.dory.feature_extractors.hybrid import TfidfMxbai
from asreviewcontrib.dory.feature_extractors.sentence_transformer_embeddings import (
    BaseSentenceTransformer,
)
from asreviewcontrib.dory.feature_extractors.utils import clean_text_inputs

# Define dataset path
dataset_path = Path("tests/data/generic_labels.csv")

# gensim is not installed on Python 3.14+ (see pyproject.toml)
requires_gensim = pytest.mark.skipif(
    find_spec("gensim") is None, reason="gensim is not installed"
)

ALL_FE_VARIANTS = (
    [(SmallHFEmbedderFE, params) for _, params in HF_TEST_CASES]
    + [(SmallSentenceTransformerFE, params) for _, params in ST_TEST_CASES]
    + [
        pytest.param(Doc2Vec, params, marks=requires_gensim)
        for _, params in DOC2VEC_TEST_CASES
    ]
)

ALL_FE_VARIANTS_IDS = (
    [test_id for test_id, _ in HF_TEST_CASES]
    + [test_id for test_id, _ in ST_TEST_CASES]
    + [test_id for test_id, _ in DOC2VEC_TEST_CASES]
)


@pytest.mark.parametrize("fe_cls,params", ALL_FE_VARIANTS, ids=ALL_FE_VARIANTS_IDS)
def test_feature_extractor_variants(fe_cls, params):
    db = asr.load_dataset(dataset_path)
    df = db.input.get_df()
    features = fe_cls(**params).fit_transform(df)

    assert features is not None, "Feature matrix is None"
    assert hasattr(features, "shape"), "Feature matrix must have a shape"
    assert features.shape[0] == len(df), "One embedding per record"
    assert features.ndim == 2, "Embeddings must be 2D (samples x features)"
    assert features.dtype.kind in {"f", "i", "u"}, "Expect numeric features"
    assert not np.allclose(features.std(axis=0), 0), "All embeddings are identical"


ALL_FE_BAD_VARIANTS = [
    (SmallHFEmbedderFE, params) for _, params in HF_BAD_TEST_CASES
] + [(SmallSentenceTransformerFE, params) for _, params in ST_BAD_TEST_CASES]

ALL_FE_BAD_VARIANTS_IDS = [test_id for test_id, _ in HF_BAD_TEST_CASES] + [
    test_id for test_id, _ in ST_BAD_TEST_CASES
]


@pytest.mark.parametrize(
    "fe_cls,params", ALL_FE_BAD_VARIANTS, ids=ALL_FE_BAD_VARIANTS_IDS
)
def test_feature_extractor_bad_variants(fe_cls, params):
    with pytest.raises(ValueError):
        db = asr.load_dataset(dataset_path)
        fe_cls(**params).fit_transform(db.input.get_df())


def test_doc2vec_without_gensim_raises(monkeypatch):
    monkeypatch.setattr(doc2vec, "GenSimDoc2Vec", None)
    db = asr.load_dataset(dataset_path)
    with pytest.raises(ImportError, match="gensim"):
        Doc2Vec(verbose=False).fit_transform(db.input.get_df())


# --- clean_text_inputs unit tests ---

MIXED_INPUTS = ["hello", None, 42, 3.14, True, ""]
EXPECTED_CLEANED = ["hello", "", "42", "3.14", "True", ""]


def test_clean_text_inputs_list():
    result = clean_text_inputs(MIXED_INPUTS)
    assert result == EXPECTED_CLEANED


def test_clean_text_inputs_series():
    s = pd.Series(MIXED_INPUTS)
    result = clean_text_inputs(s)
    assert result == EXPECTED_CLEANED


def test_clean_text_inputs_ndarray():
    arr = np.array(MIXED_INPUTS, dtype=object)
    result = clean_text_inputs(arr)
    assert result == EXPECTED_CLEANED


def test_clean_text_inputs_series_with_nan():
    s = pd.Series([np.nan, "text", None])
    result = clean_text_inputs(s)
    assert result == ["", "text", ""]


def test_clean_text_inputs_invalid_type():
    with pytest.raises(ValueError):
        clean_text_inputs("not a list or array")


# --- Integration: base embedder transform with non-string inputs ---

SMALL_ST_MODEL = "sentence-transformers/paraphrase-MiniLM-L3-v2"
SMALL_HF_MODEL = "google/bert_uncased_L-2_H-128_A-2"

NON_STRING_INPUTS = [
    ["hello world", None, 42],
    pd.Series(["hello world", None, 42]),
    np.array(["hello world", None, 42], dtype=object),
]
NON_STRING_INPUT_IDS = ["list", "series", "ndarray"]


@pytest.mark.parametrize("X", NON_STRING_INPUTS, ids=NON_STRING_INPUT_IDS)
def test_sentence_transformer_transform_non_strings(X):
    model = BaseSentenceTransformer(model_name=SMALL_ST_MODEL, verbose=False)
    embeddings = model.transform(X)
    assert embeddings.shape == (3, embeddings.shape[1])
    assert embeddings.dtype.kind == "f"


@pytest.mark.parametrize("X", NON_STRING_INPUTS, ids=NON_STRING_INPUT_IDS)
def test_hf_embedder_transform_non_strings(X):
    model = HFEmbedder(model_name=SMALL_HF_MODEL, verbose=False)
    embeddings = model.transform(X)
    assert embeddings.shape == (3, embeddings.shape[1])
    assert embeddings.dtype.kind == "f"


# --- tfidf-mxbai hybrid (small embedding model, so no mxbai download) ---


@pytest.mark.parametrize("weight", [0.75, 2.0])
def test_tfidf_mxbai_blocks(weight):
    db = asr.load_dataset(dataset_path)
    df = db.input.get_df()
    fe = TfidfMxbai(model_name=SMALL_ST_MODEL, embedding_weight=weight, verbose=False)
    X = fe.fit_transform(df)

    assert sp.issparse(X) and X.format == "csr"
    assert X.dtype == np.float32
    assert X.shape[0] == len(df)

    n_tfidf = len(fe.named_transformers["tfidf"].named_steps["tfidf"].vocabulary_)
    X_tfidf, X_emb = X[:, :n_tfidf], X[:, n_tfidf:].toarray()
    # Lexical block: TF-IDF rows are L2-normalized (or empty).
    tfidf_norms = sp.linalg.norm(X_tfidf, axis=1)
    assert np.all(np.isclose(tfidf_norms, 1, atol=1e-5) | np.isclose(tfidf_norms, 0))
    # Semantic block: unit-norm embeddings scaled by the weight.
    assert X_emb.shape[1] > 0
    np.testing.assert_allclose(np.linalg.norm(X_emb, axis=1), weight, rtol=1e-5)


def test_tfidf_mxbai_float16_embeddings(monkeypatch):
    # mxbai-embed-large-v1 returns float16, which scipy.sparse can't stack.
    to_numpy = BaseSentenceTransformer._to_numpy
    monkeypatch.setattr(
        BaseSentenceTransformer,
        "_to_numpy",
        lambda self, arr: to_numpy(self, arr).astype(np.float16),
    )
    db = asr.load_dataset(dataset_path)
    df = db.input.get_df()
    X = TfidfMxbai(model_name=SMALL_ST_MODEL, verbose=False).fit_transform(df)
    assert sp.issparse(X) and X.dtype == np.float32


def test_tfidf_mxbai_ngram_range_roundtrip():
    # JSON turns tuples into lists; the extractor must store a tuple again.
    fe = TfidfMxbai(ngram_range=[1, 3], verbose=False)
    assert fe.ngram_range == (1, 3)
    assert fe.named_transformers["tfidf"].ngram_range == (1, 3)
    assert fe.get_params(deep=False)["embedding_weight"] == 0.75
