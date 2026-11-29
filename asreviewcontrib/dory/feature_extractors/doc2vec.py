__all__ = ["Doc2Vec"]

import numpy as np
from asreview.models.feature_extractors import TextMerger
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

# gensim is not installed on Python 3.14+ because it has no release for it yet.
# The import is guarded so ASReview can still list and load Dory's other models.
try:
    from gensim.models.doc2vec import Doc2Vec as GenSimDoc2Vec
    from gensim.models.doc2vec import TaggedDocument
    from gensim.utils import simple_preprocess
except ImportError:
    GenSimDoc2Vec = None

GENSIM_MISSING_MESSAGE = (
    "Doc2Vec requires the 'gensim' package, which is not installed. gensim has "
    "no release for Python 3.14 or newer yet, so asreview-dory only installs it "
    "on Python 3.13 and older. Use Python 3.13 or older, or install gensim from "
    "conda-forge (conda install -c conda-forge gensim)."
)


def _check_gensim():
    if GenSimDoc2Vec is None:
        raise ImportError(GENSIM_MISSING_MESSAGE)


class Doc2Vec(Pipeline):
    name = "doc2vec"
    label = "Doc2Vec"

    def __init__(self, **kwargs):
        super().__init__(
            [
                ("text_merger", TextMerger(columns=["title", "abstract"])),
                ("doc2vec", Doc2VecBase(**kwargs)),
            ]
        )


class Doc2VecBase(BaseEstimator, TransformerMixin):
    """
    Doc2Vec feature extraction technique (``doc2vec``).

    Feature extraction technique provided by the `gensim
    <https://radimrehurek.com/gensim/>`__ package. It trains a model to generate
    document embeddings, which can reduce dimensionality and accelerate modeling.

    .. note::

        gensim has no release for Python 3.14 or newer yet, so asreview-dory
        does not install it there and fitting raises an ``ImportError``.

    .. note::

        For fully reproducible runs, limit the model to a single worker thread
        (`n_jobs=1`) to eliminate potential variability due to thread scheduling.

    Parameters
    ----------
    vector_size : int, optional
        Dimensionality of the feature vectors. Default: 40
    epochs : int, optional
        Number of epochs to train the model. Default: 33
    min_count : int, optional
        Ignores all words with total frequency lower than this. Default: 1
    n_jobs : int, optional
        Number of threads to use during training. Default: 1
    window : int, optional
        Maximum distance between the current and predicted word. Default: 7
    dm_concat : bool, optional
        If True, concatenate word vectors. Default: False
    dm : int, optional
        Training model:
        - 0: Distributed Bag of Words (DBOW)
        - 1: Distributed Memory (DM)
        - 2: Both DBOW and DM (concatenated embeddings). Default: 2
    dbow_words : bool, optional
        Train word vectors alongside DBOW. Default: False
    verbose : bool, optional
        Print progress and status updates. Default: True
    """

    def __init__(
        self,
        vector_size=40,
        epochs=33,
        min_count=1,
        n_jobs=1,
        window=7,
        dm_concat=False,
        dm=2,
        dbow_words=False,
        verbose=True,
    ):
        self.vector_size = int(vector_size)
        self.epochs = int(epochs)
        self.min_count = int(min_count)
        self.n_jobs = int(n_jobs)
        self.window = int(window)
        self.dm_concat = 1 if dm_concat else 0
        self.dm = int(dm)
        self.dbow_words = 1 if dbow_words else 0
        self.verbose = verbose
        self._model_instance = None

    def fit(self, X, y=None):
        _check_gensim()
        if self.verbose:
            print("Preparing corpus...")
        corpus = [
            TaggedDocument(simple_preprocess(text), [i])
            for i, text in enumerate(X)
        ]

        model_param = {
            "vector_size": self.vector_size,
            "epochs": self.epochs,
            "min_count": self.min_count,
            "workers": self.n_jobs,
            "window": self.window,
            "dm_concat": self.dm_concat,
            "dbow_words": self.dbow_words,
        }

        if self.dm == 2:
            # Train both DM and DBOW models
            model_param["vector_size"] = int(self.vector_size / 2)
            if self.verbose:
                print("Training DM model...")
            self._model_dm = self._train_model(corpus, **model_param, dm=1)
            if self.verbose:
                print("Training DBOW model...")
            self._model_dbow = self._train_model(corpus, **model_param, dm=0)
        else:
            if self.verbose:
                print(f"Training single model with dm={self.dm}...")
            self._model_instance = self._train_model(corpus, **model_param, dm=self.dm)

        return self

    def transform(self, texts):
        _check_gensim()
        if self.verbose:
            print("Preparing corpus for transformation...")
        corpus = [
            TaggedDocument(simple_preprocess(text), [i])
            for i, text in enumerate(texts)
        ]

        if self.dm == 2:
            X_dm = self._infer_vectors(self._model_dm, corpus)
            X_dbow = self._infer_vectors(self._model_dbow, corpus)
            X = np.concatenate((X_dm, X_dbow), axis=1)
        else:
            X = self._infer_vectors(self._model_instance, corpus)

        if self.verbose:
            print("Finished transforming texts to vectors.")

        return X

    def _train_model(self, corpus, *args, **kwargs):
        model = GenSimDoc2Vec(*args, **kwargs)
        if self.verbose:
            print("Building vocabulary...")
        model.build_vocab(corpus)
        if self.verbose:
            print("Training model...")
        model.train(corpus, total_examples=model.corpus_count, epochs=model.epochs)
        if self.verbose:
            print("Model training complete.")
        return model

    def _infer_vectors(self, model, corpus):
        if self.verbose:
            print("Inferring vectors for documents...")
        X = [model.infer_vector(doc.words) for doc in corpus]
        if self.verbose:
            print("Vector inference complete.")
        return np.array(X)
