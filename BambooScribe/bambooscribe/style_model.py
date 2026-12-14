"""Cross-fitted supervised image-pair features and optional RBF-SVM."""
import numpy as np
from scipy.linalg import solve
from sklearn.preprocessing import normalize
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .metric_learning import Kissme
from .model import ImageReducer
from .style_search import groups

BASE_FAMILIES = ("hog", "lbp", "shape", "dinov2")


class StyleProfile:
    """Learn affinities to anonymous components derived only from positive training edges."""

    def __init__(self, config):
        self.config = config

    def embed(self, raw):
        return np.column_stack([normalize(raw[key] - mean) for key, mean in self.means.items()]) / np.sqrt(len(self.means))

    def kernel(self, vectors):
        k = vectors @ self.anchors.T
        bandwidth = self.config["bandwidth"]
        return np.exp((k - 1) * bandwidth) if bandwidth else k

    def fit(self, raw, pairs):
        self.means = {key: raw[key].mean(axis=0) for key in self.config["names"]}
        x = self.embed(raw)
        labels = groups(pairs, len(x))
        used = np.bincount(labels)[labels] >= self.config.get("min_size", 2)
        component = np.unique(labels[used], return_inverse=True)[1]
        if len(component) == 0:
            raise ValueError("No positive training components")
        self.anchors = x[used]
        targets = np.eye(component.max()+1)[component]
        system = self.kernel(self.anchors).astype(float)
        system.flat[::len(component)+1] += self.config["ridge"]
        self.coef = solve(system, targets, assume_a="pos")
        if not self.config["bandwidth"]:
            self.projection = self.anchors.T @ self.coef
            del self.anchors, self.coef
        return self

    def project(self, raw):
        x = self.embed(raw)
        scores = self.kernel(x) @ self.coef if self.config["bandwidth"] else x @ self.projection
        return normalize(np.maximum(scores, 0)**self.config["exponent"])

    def features(self, raw, a, b):
        profile = self.project(raw)
        left, right = profile[a], profile[b]
        dot = (left * right).sum(axis=1)
        overlap = np.minimum(left, right).sum(axis=1) / np.maximum(np.maximum(left, right).sum(axis=1), 1e-9)
        shared = (left * right).max(axis=1)
        return np.column_stack([dot, overlap, shared])


class PairFeatures:
    def __init__(self, config):
        self.profile = StyleProfile(config)

    def fit(self, raw, pairs):
        self.profile.fit(raw, pairs)
        self.reducer = ImageReducer(BASE_FAMILIES).fit(raw)
        x = self.reducer.transform(raw)
        a, b, y = pairs
        self.metric = Kissme().fit(x[a]-x[b], y)
        return self

    def transform(self, raw, a, b):
        features = self.profile.features(raw, a, b)
        x = self.reducer.transform(raw)
        return np.column_stack([features, self.metric.distance(x[a]-x[b])])


def cross_fit(raw, pairs, config, n_parts=5):
    # Hold BOTH endpoints out of the graph, centering, PCA and distance estimation.
    n = len(raw["shape"])
    fold = np.random.default_rng(64037).permutation(n) % n_parts
    a, b, y = pairs
    result = np.full((len(y), 4), np.nan)
    for i in range(n_parts):
        for j in range(i, n_parts):
            target = (np.minimum(fold[a], fold[b]) == i) & (np.maximum(fold[a], fold[b]) == j)
            if not target.any():
                continue
            keep = (fold != i) & (fold != j)
            train = keep[a] & keep[b]
            index = np.cumsum(keep) - 1
            training = {k:v[keep] for k,v in raw.items()}
            fitted = PairFeatures(config).fit(training, (index[a[train]], index[b[train]], y[train]))
            subset, positions = np.unique(np.stack([a[target], b[target]]), return_inverse=True)
            x = {k:v[subset] for k,v in raw.items()}
            left, right = positions.reshape(2, -1)
            result[target] = fitted.transform(x, left, right)
    if not np.isfinite(result).all():
        raise ValueError("Invalid cross-fitted features")
    return result


def svm():
    return make_pipeline(StandardScaler(), SVC(C=1, kernel="rbf", gamma="scale"))


class ProfileVerifier:
    """The compact two-image decision rule, with column indices fixed by the search."""

    def __init__(self, config, columns):
        self.config = config
        self.columns = columns

    def fit(self, raw, pairs):
        self.encoder = PairFeatures(self.config).fit(raw, pairs)
        self.classifier = None
        if self.columns:
            design = cross_fit(raw, pairs, self.config)
            self.classifier = svm().fit(design[:, self.columns], pairs[2])
        return self

    def score(self, raw, a, b):
        if self.classifier is None:
            return self.encoder.profile.features(raw, a, b)[:, 0]
        values = self.encoder.transform(raw, a, b)
        return self.classifier.decision_function(values[:, self.columns])
