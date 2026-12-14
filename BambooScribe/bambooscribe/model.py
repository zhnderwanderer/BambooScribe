"""Models for pairwise verification. Higher scores support a common writer."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import SVC

from .metric_learning import Kissme, cosine_similarity, symmetric_pairs


def validation_threshold(labels, scores):
    """Maximize validation Youden J; ties go to the higher threshold."""
    fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    thresholds[0] = np.nextafter(np.max(scores), np.inf, dtype=np.float64)
    return float(thresholds[np.argmax(tpr-fpr)])


def measure(labels, scores, threshold):
    pred = scores >= threshold
    pos = labels == 1
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    # Linear interpolation of the empirical ROC across the sign change.
    fnr = 1-tpr
    i = np.searchsorted(fpr-fnr, 0)
    if fpr[i] == fnr[i]:
        eer = fpr[i]
    else:
        a, b = (fpr-fnr)[i-1:i+1]
        eer = fpr[i-1] - a*(fpr[i]-fpr[i-1])/(b-a)
    return dict(n=len(labels), positives=int(pos.sum()), negatives=int((~pos).sum()),
                threshold=float(threshold), auc=float(roc_auc_score(labels, scores)),
                balanced_accuracy=float(balanced_accuracy_score(labels, pred)),
                accuracy=float(accuracy_score(labels, pred)), f1=float(f1_score(labels, pred, zero_division=0)),
                far=float(pred[~pos].mean()), frr=float(1-pred[pos].mean()), eer=float(eer))


class ImageReducer:
    """Center, scale and reduce each training family, then equalize family norms."""

    def __init__(self, families, components=32):
        self.families = tuple(families)
        self.components = components

    def fit(self, training_images):
        self.transforms = {}
        for family in self.families:
            x = training_images[family]
            scaler = StandardScaler().fit(x)
            scaled = scaler.transform(x)
            n = min(self.components, len(x)-1, x.shape[1])
            if n < 1:
                raise ValueError("At least two training images required.")
            if not np.any(scaled):
                self.transforms[family] = (scaler, None, 1)
                continue
            pca = PCA(n_components=n, svd_solver="randomized", random_state=0).fit(scaled)
            tolerance = pca.singular_values_.max() * max(scaled.shape) * np.finfo(np.float32).eps
            rank = max(1, int((pca.singular_values_ > tolerance).sum()))
            self.transforms[family] = (scaler, pca, rank)
        return self

    def transform(self, images):
        blocks = []
        for family in self.families:
            scaler, pca, rank = self.transforms[family]
            x = scaler.transform(images[family])
            block = x[:, :1] if pca is None else pca.transform(x)[:, :rank]
            blocks.append(normalize(block))
        return np.column_stack(blocks)


class VerificationModel:
    def __init__(self, families, kind, c=1.0, use_metric=False):
        self.families, self.kind, self.c, self.use_metric = tuple(families), kind, c, use_metric

    def image_features(self, images):
        if self.kind in ("cosine", "euclidean"):
            return normalize(images["hog"])
        if self.kind == "majority":
            return np.empty((len(images["hog"]), 0))
        return self.reducer.transform(images)

    def fit(self, images, left, right, labels, reducer=None):
        self.metric = None
        self.classifier = None
        self.majority_score = float(labels.mean() > 0.5)
        if self.kind in ("cosine", "euclidean", "majority"):
            return self
        self.reducer = reducer if reducer is not None else ImageReducer(self.families).fit(images)
        x = self.image_features(images)
        if self.use_metric:
            self.metric = Kissme().fit(x[left]-x[right], labels)
        if self.kind == "kissme":
            return self
        classifier = (LogisticRegression(C=self.c, max_iter=1000) if self.kind == "logistic"
                      else SVC(C=self.c, kernel="rbf", gamma="scale", cache_size=256))
        self.classifier = make_pipeline(StandardScaler(), classifier)
        self.classifier.fit(symmetric_pairs(x[left], x[right], self.metric), labels)
        return self

    def score(self, images, left, right, batch_size=1024):
        if self.kind == "majority":
            return np.full(len(left), self.majority_score)
        x = self.image_features(images)
        scores = []
        for start in range(0, len(left), batch_size):
            sl = slice(start, start+batch_size)
            a, b = x[left[sl]], x[right[sl]]
            if self.kind == "cosine":
                scores.append(cosine_similarity(a, b))
            elif self.kind == "euclidean":
                scores.append(-np.linalg.norm(a-b, axis=1))
            elif self.kind == "kissme":
                scores.append(-self.metric.distance(a-b))
            else:
                scores.append(self.classifier.decision_function(symmetric_pairs(a, b, self.metric)))
        return np.concatenate(scores).astype(float)
