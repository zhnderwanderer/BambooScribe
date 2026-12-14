"""Symmetric descriptors and regularized KISSME (Köstinger et al., 2012)."""
import numpy as np
from scipy.linalg import solve


def cosine_similarity(a, b):
    denominator = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.divide(np.einsum("ij,ij->i", a, b), denominator,
                     out=np.zeros_like(denominator), where=denominator > 0)


def symmetric_pairs(a, b, metric=None):
    diff = a - b
    columns = [np.abs(diff), a * b, np.linalg.norm(diff, axis=1), 1 - cosine_similarity(a, b)]
    if metric is not None:
        columns.append(metric.distance(diff))
    return np.column_stack(columns)


class Kissme:
    """Estimate symmetric uncentered second moments of signed pair differences."""

    def fit(self, differences, labels, regularization=0.05):
        identity = np.eye(differences.shape[1])

        def precision(rows):
            cov = np.asarray(rows, dtype=float).T @ rows / len(rows)
            scale = max(np.trace(cov) / len(cov), 1e-8)
            return solve(cov + regularization*scale*identity, identity, assume_a="pos")

        positive, negative = differences[labels == 1], differences[labels == 0]
        if not len(positive) or not len(negative):
            raise ValueError("KISSME requires genuine and impostor pairs.")
        raw = precision(positive) - precision(negative)
        eigenvalues, vectors = np.linalg.eigh((raw + raw.T) / 2)
        keep = eigenvalues > max(1e-10, max(0., eigenvalues[-1])*1e-10)
        self.eigenvalues = eigenvalues
        self.factor = vectors[:, keep] * np.sqrt(eigenvalues[keep])
        return self

    def distance(self, differences):
        return np.linalg.norm(differences @ self.factor, axis=1)
