"""Inductive graph descriptors. Queries connect only to frozen training vertices."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import softmax
from sklearn.preprocessing import normalize

from .style_model import StyleProfile, svm
from .style_search import groups


def transition(similarity, k, exclude_self=False):
    if exclude_self:
        similarity = similarity.copy()
        np.fill_diagonal(similarity, -np.inf)
    k = min(k, similarity.shape[1]-int(exclude_self))
    indices = np.argpartition(-similarity, k-1, axis=1)[:, :k]
    values = np.take_along_axis(similarity, indices, axis=1)
    weights = softmax(values / .075, axis=1)
    rows = np.repeat(np.arange(len(indices)), k)
    return csr_matrix((weights.ravel(), (rows,indices.ravel())), shape=similarity.shape)


class GraphProfile(StyleProfile):
    """Mix the previous ridge profile with a random walk on a train-only visual kNN graph."""
    def fit(self, raw, pairs):
        super().fit(raw,pairs)
        if self.config.get("conflict"):
            comp = groups(pairs,len(next(iter(raw.values()))))
            labels = np.unique(comp[np.bincount(comp)[comp]>=2])
            index = np.full(comp.max()+1,-1)
            index[labels] = np.arange(len(labels))
            a,b,y = pairs
            left,right = index[comp[a]],index[comp[b]]
            valid = (y==0) & (left>=0) & (right>=0)
            self.forbidden = np.zeros((len(labels),len(labels)))
            self.forbidden[left[valid],right[valid]] = 1
            self.forbidden[right[valid],left[valid]] = 1
        if self.config.get("mix",0):
            x = self.embed(raw)
            comp = groups(pairs,len(x))
            selected = np.bincount(comp)[comp] >= 2
            self.vertices = x[selected]
            ids = np.unique(comp[selected],return_inverse=True)[1]
            base = np.eye(ids.max()+1)[ids]
            self.targets = base
            if self.config["steps"]:
                graph = transition(self.vertices @ self.vertices.T,self.config["k"],exclude_self=True)
                for _ in range(self.config["steps"]):
                    self.targets = .25*base + .75*(graph @ self.targets)
        return self

    def comparison(self, raw, a, b):
        if not self.config.get("conflict"):
            return self.features(raw,a,b)[:,:2]
        profile = self.project(raw)
        left,right = profile[a],profile[b]
        cosine = (left*right).sum(axis=1)
        overlap = np.minimum(left,right).sum(axis=1)/np.maximum(np.maximum(left,right).sum(axis=1),1e-9)
        mass = normalize(profile**self.config["conflict"],norm="l1")
        conflict = ((mass[a] @ self.forbidden)*mass[b]).sum(axis=1)
        return np.column_stack([cosine,overlap,conflict])

    def project(self, raw):
        profile = super().project(raw)
        mix = self.config.get("mix",0)
        if not mix:
            return profile
        links = transition(self.embed(raw) @ self.vertices.T,self.config["k"])
        return normalize((1-mix)*profile + mix*normalize(links @ self.targets))


def cross_fitted_features(raw, pairs, config):
    # Reproduce the previous split schedule. Every endpoint is outside its own training graph.
    n = len(next(iter(raw.values())))
    fold = np.random.default_rng(64037).permutation(n) % 5
    a,b,y = pairs
    output = np.full((len(a),3 if config.get("conflict") else 2),np.nan)
    assignments = np.sort(np.stack([fold[a],fold[b]],axis=1),axis=1)
    for i,j in np.unique(assignments,axis=0):
        target = (assignments[:,0]==i) & (assignments[:,1]==j)
        keep = (fold!=i) & (fold!=j)
        edges = keep[a] & keep[b]
        index = np.cumsum(keep)-1
        graph = GraphProfile(config).fit({k:raw[k][keep] for k in config["names"]},
                                        (index[a[edges]],index[b[edges]],y[edges]))
        ix, inverse = np.unique(np.stack([a[target],b[target]]), return_inverse=True)
        left,right = inverse.reshape(2,-1)
        features = graph.comparison({k:raw[k][ix] for k in config["names"]},left,right)
        output[target] = features
    if not np.isfinite(output).all():
        raise ValueError("Invalid cross-fitted features")
    return output


class GraphVerifier:
    def __init__(self,config):
        self.config = config

    def fit(self, raw, pairs):
        self.graph = GraphProfile(self.config).fit(raw,pairs)
        self.classifier = svm().fit(cross_fitted_features(raw,pairs,self.config),pairs[2])
        return self

    def score(self, raw, a, b):
        return self.classifier.decision_function(self.graph.comparison(raw,a,b))
