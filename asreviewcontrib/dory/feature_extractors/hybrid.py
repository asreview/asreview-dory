__all__ = ["TfidfMxbai"]

import numpy as np
import torch
from asreview.models.feature_extractors import Tfidf
from sklearn.pipeline import FeatureUnion

from .sentence_transformer_embeddings import MXBAI
from .utils import AsFloat32


class _MXBAIFloat32(MXBAI):
    """
    L2-normalized mxbai embeddings as float32.

    mxbai-embed-large-v1 returns float16 embeddings, which scipy.sparse (used to
    stack them next to TF-IDF) can't hold. This keeps the "sentence_transformer"
    step, so ``asreview dory cache`` still finds the model.
    """

    def __init__(
        self,
        columns: list[str] | None = None,
        sep: str = " ",
        model_name: str | None = None,
        device: int | str | torch.device | None = None,
        verbose: bool = True,
    ):
        super().__init__(
            columns=columns,
            sep=sep,
            model_name=model_name,
            normalize="l2",
            device=device,
            verbose=verbose,
        )
        self.steps.append(("as_float32", AsFloat32()))


class TfidfMxbai(FeatureUnion):
    """
    Lexical + semantic hybrid feature extractor (``tfidf-mxbai``).

    Concatenates TF-IDF features with mxbai sentence embeddings,
    ``[TF-IDF | embedding_weight * mxbai]``, so that a single (linear)
    classifier can use keyword and semantic signal at the same time. Both blocks
    have L2-normalized rows, so ``embedding_weight`` sets how much the semantic
    block counts relative to the lexical one.

    In SYNERGY+ simulations this matched choosing, per dataset in hindsight,
    the better of a TF-IDF model (ELAS u4) and an mxbai model (ELAS h3). The
    defaults are the tuned values behind ELAS h4.

    The output is a sparse float32 matrix. The embedding block is dense, so
    memory use is about twice that of mxbai alone (values plus sparse
    indices).

    Parameters
    ----------
    columns : list of str or None, default=None
        Columns to merge into the text, for both blocks.
        Defaults to ["title", "abstract"].
    sep : str, default=" "
        Separator used when joining the columns.
    embedding_weight : float, default=0.75
        Multiplier on the (L2-normalized) mxbai block.
    ngram_range : tuple (min_n, max_n), default=(1, 2)
        TF-IDF word n-gram range.
    min_df : float or int, default=1
        TF-IDF minimum document frequency.
    max_df : float or int, default=0.84
        TF-IDF maximum document frequency.
    sublinear_tf : bool, default=True
        Use 1 + log(tf) in TF-IDF.
    model_name : str or None, default=None
        Sentence-transformers model for the embedding block. Defaults to
        mxbai-embed-large-v1; overriding it is meant for tests and experiments.
    device : int, str, torch.device, or None, default=None
        Device for the embedding model. If None, a GPU is used when available.
    verbose : bool, default=True
        Print progress while embedding.
    """

    name = "tfidf-mxbai"
    label = "TF-IDF + mxbai (hybrid)"

    def __init__(
        self,
        columns: list[str] | None = None,
        sep: str = " ",
        embedding_weight: float = 0.75,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: float | int = 1,
        max_df: float | int = 0.84,
        sublinear_tf: bool = True,
        model_name: str | None = None,
        device: int | str | torch.device | None = None,
        verbose: bool = True,
    ):
        self.columns = ["title", "abstract"] if columns is None else columns
        self.sep = sep
        self.embedding_weight = embedding_weight
        self.ngram_range = tuple(ngram_range)
        self.min_df = min_df
        self.max_df = max_df
        self.sublinear_tf = sublinear_tf
        self.model_name = model_name
        self.device = device
        self.verbose = verbose

        super().__init__(
            [
                (
                    "tfidf",
                    Tfidf(
                        columns=self.columns,
                        sep=self.sep,
                        ngram_range=self.ngram_range,
                        min_df=self.min_df,
                        max_df=self.max_df,
                        sublinear_tf=self.sublinear_tf,
                        dtype=np.float32,
                    ),
                ),
                (
                    "mxbai",
                    _MXBAIFloat32(
                        columns=self.columns,
                        sep=self.sep,
                        model_name=self.model_name,
                        device=self.device,
                        verbose=self.verbose,
                    ),
                ),
            ],
            transformer_weights={"mxbai": self.embedding_weight},
        )
