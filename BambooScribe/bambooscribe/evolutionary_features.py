"""Bounded, symmetric numerical features for offline SVM program search.

pair_bank takes only named image matrices and two positional index vectors. It
does not fit transforms or expose the indices to candidate programs. Coordinates
follow classic-1 in features.py. Histograms are L1-normalized independently;
an empty histogram represents a separate 'absent' bin. Each primitive is in
[0,1]. A program is a flat list of 1–48 vetted scalar expressions. The fitted
transformer discards constant and duplicate output columns using training rows
only. It never consumes y, parses Python, reads files, or calls external code.
"""
import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


def feature_catalog(include_dino=False):
    """Return primitive descriptions suitable for a JSON archive or a report."""
    info = {}

    def add(group, name, formula):
        info[name] = {"group": group, "formula": formula}

    add("hog", "hog_cosine", "1 - cosine over all 1764 nonnegative HOG coordinates")
    add("hog", "hog_orientation_hellinger", "Hellinger of 9 directions summed over blocks and cells")
    for name, formula in (
        ("hellinger_mean", "mean Hellinger across 49 blocks"),
        ("hellinger_q75", "75th percentile of Hellinger across 49 blocks"),
        ("chi2_mean", "mean symmetric half-chi-square across 49 blocks"),
        ("intersection_loss", "mean (1 - histogram intersection) across 49 blocks"),
    ):
        add("hog", "hog_block_" + name, formula + ", 36 ordered cell-direction bins per block")
    add("hog", "hog_center_hellinger", "mean block Hellinger on central 3x3 of the 7x7 HOG grid")
    add("hog", "hog_outer_hellinger", "mean block Hellinger on remaining 40 HOG grid positions")
    for scale, bins in (("fine", 10), ("coarse", 18)):
        for name, formula in (
            ("hellinger_mean", "mean Hellinger"), ("hellinger_q75", "75th percentile Hellinger"),
            ("chi2_mean", "mean symmetric half-chi-square"),
            ("intersection_loss", "mean (1 - histogram intersection)"),
        ):
            add("lbp", f"lbp_{scale}_{name}", f"{formula} across four quadrants, {bins} bins each")
    for name, formula in (
        ("ink_fraction_abs", "absolute difference in ink / valid image area"),
        ("skeleton_length_rel", "relative difference in skeleton pixels / image side"),
        ("endpoint_rate_abs", "absolute difference in endpoints / skeleton pixels"),
        ("junction_rate_abs", "absolute difference in junctions / skeleton pixels"),
        ("component_count_rel", "relative difference in connected-component counts"),
        ("largest_component_abs", "absolute difference in largest-component fraction of ink"),
    ):
        add("shape", name, formula)
    for name, formula in (
        ("width_mean_rel", "relative difference in mean skeleton stroke width"),
        ("width_mean_min", "min of two mean widths, transformed by x/(1+x)"),
        ("width_mean_max", "max of two mean widths, transformed by x/(1+x)"),
        ("width_q10_rel", "relative difference in 10th percentile stroke widths"),
        ("width_median_rel", "relative difference in median stroke widths"),
        ("width_q90_rel", "relative difference in 90th percentile stroke widths"),
        ("width_iqr_rel", "relative difference in within-image stroke-width interquartile ranges"),
        ("width_quantiles_rel_mean", "mean coordinatewise relative gap over q10,q25,q50,q75,q90"),
    ):
        add("width", name, formula)
    for stat, bins in (("direction", 12), ("turn", 8)):
        for name, formula in (("hellinger", "Hellinger"), ("chi2", "symmetric half-chi-square")):
            add("contour", f"contour_{stat}_{name}", f"{formula} over {bins} contour {stat} bins")
    if include_dino:
        add("dinov2", "dinov2_cosine", "(1 - cosine) / 2 on 384-dimensional signed frozen CLS vector")
        add("dinov2", "dinov2_l2_rel", "Euclidean distance / sum of the two CLS vector norms")
    return info


def base_feature_names(include_dino=False):
    return tuple(feature_catalog(include_dino))


def _divide(num, den):
    # Nonnegative denominators in these formulas; define zero over zero as zero.
    return np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den > 0)


def _relative(a, b):
    return _divide(np.abs(a-b), np.abs(a) + np.abs(b))


def _cosine_gap(a, b, signed=False):
    an = np.linalg.norm(a, axis=-1)
    bn = np.linalg.norm(b, axis=-1)
    cosine = _divide((a*b).sum(axis=-1), an*bn)
    gap = 1 - np.clip(cosine, -1 if signed else 0, 1)
    gap[(an == 0) & (bn == 0)] = 0
    return gap / 2 if signed else gap


def _hist_gaps(a, b):
    """L1 normalize the last axis. Handle absent and observed histograms separately."""
    pa = _divide(a, a.sum(axis=-1, keepdims=True))
    pb = _divide(b, b.sum(axis=-1, keepdims=True))
    absent = np.logical_xor(a.sum(axis=-1) == 0, b.sum(axis=-1) == 0)
    delta = pa - pb
    # Total variation equals one minus histogram intersection, including absence.
    hell = np.sqrt(.5 * (np.square(np.sqrt(pa)-np.sqrt(pb)).sum(axis=-1) + absent))
    chi = .5 * (_divide(delta*delta, pa+pb).sum(axis=-1) + absent)
    intersection_loss = .5 * (np.abs(delta).sum(axis=-1) + absent)
    return hell, chi, intersection_loss


def _batch(raw, left, right):
    bank = {}
    a, b = (np.asarray(raw["hog"][idx], dtype=float) for idx in (left, right))
    bank["hog_cosine"] = _cosine_gap(a,b)
    a, b = (x.reshape(-1,7,7,4,9) for x in (a,b))
    bank["hog_orientation_hellinger"] = _hist_gaps(a.sum(axis=(1,2,3)), b.sum(axis=(1,2,3)))[0]
    hell, chi, inter = _hist_gaps(a.reshape(-1,49,36), b.reshape(-1,49,36))
    bank.update(hog_block_hellinger_mean=hell.mean(axis=1), hog_block_hellinger_q75=np.quantile(hell,.75,axis=1),
                hog_block_chi2_mean=chi.mean(axis=1), hog_block_intersection_loss=inter.mean(axis=1))
    core = np.zeros((7,7),dtype=bool)
    core[2:5,2:5] = True
    bank["hog_center_hellinger"] = hell[:,core.ravel()].mean(axis=1)
    bank["hog_outer_hellinger"] = hell[:,~core.ravel()].mean(axis=1)
    for scale, bins, start in (("fine",10,0),("coarse",18,40)):
        a, b = (raw["lbp"][idx,start:start+4*bins].astype(float).reshape(-1,4,bins) for idx in (left,right))
        hell, chi, inter = _hist_gaps(a,b)
        for key, values in (("hellinger_mean", hell.mean(axis=1)), ("hellinger_q75", np.quantile(hell,.75,axis=1)),
                            ("chi2_mean", chi.mean(axis=1)), ("intersection_loss", inter.mean(axis=1))):
            bank[f"lbp_{scale}_{key}"] = values
    a, b = (raw["shape"][idx].astype(float) for idx in (left,right))
    gap = np.abs(a-b)
    bank.update(ink_fraction_abs=gap[:,0], skeleton_length_rel=_relative(a[:,1],b[:,1]),
                endpoint_rate_abs=gap[:,2], junction_rate_abs=gap[:,3],
                component_count_rel=_relative(a[:,4],b[:,4]), largest_component_abs=gap[:,5])
    lo, hi = np.minimum(a[:,6],b[:,6]), np.maximum(a[:,6],b[:,6])
    bank.update(width_mean_rel=_relative(a[:,6],b[:,6]), width_mean_min=lo/(1+lo), width_mean_max=hi/(1+hi),
                width_q10_rel=_relative(a[:,7],b[:,7]), width_median_rel=_relative(a[:,9],b[:,9]),
                width_q90_rel=_relative(a[:,11],b[:,11]), width_iqr_rel=_relative(a[:,10]-a[:,8],b[:,10]-b[:,8]),
                width_quantiles_rel_mean=_relative(a[:,7:12],b[:,7:12]).mean(axis=1))
    for position, key in ((slice(12,24),"direction"), (slice(24,32),"turn")):
        hell, chi, _ = _hist_gaps(a[:,position],b[:,position])
        bank[f"contour_{key}_hellinger"], bank[f"contour_{key}_chi2"] = hell, chi
    if "dinov2" in raw:
        a, b = (raw["dinov2"][idx].astype(float) for idx in (left,right))
        bank["dinov2_cosine"] = _cosine_gap(a,b,signed=True)
        bank["dinov2_l2_rel"] = _divide(np.linalg.norm(a-b,axis=1), np.linalg.norm(a,axis=1)+np.linalg.norm(b,axis=1))
    return bank


def pair_bank(raw, ia, ib):
    """Return a numeric feature frame. Endpoints are positional indices into aligned image matrices."""
    dims = {"hog":1764, "lbp":112, "shape":32}
    if "dinov2" in raw:
        dims["dinov2"] = 384
    if set(raw) != set(dims):
        raise ValueError(f"Expected only image matrices {tuple(dims)}")
    n = None
    for name, dim in dims.items():
        arr = raw[name]
        if not isinstance(arr,np.ndarray) or arr.ndim != 2 or arr.shape[1] != dim or arr.dtype.kind not in "fiu":
            raise ValueError(f"{name} requires a numeric N x {dim} matrix")
        if n is not None and len(arr) != n:
            raise ValueError("All image matrices must be aligned")
        n = len(arr)
    left, right = np.asarray(ia), np.asarray(ib)
    if left.shape != right.shape or left.ndim != 1:
        raise ValueError("Two one-dimensional index vectors of identical length required")
    for idx in (left,right):
        if idx.size and (idx.dtype.kind not in "iu" or idx.min()<0 or idx.max()>=n):
            raise ValueError("Invalid image index")
    # Validate only rows participating in this split. Inaccessible image rows
    # (including held-out images during search) do not influence the result.
    used = np.unique(np.concatenate([left,right])).astype(np.intp)
    for start in range(0,len(used),128):
        selected = used[start:start+128]
        for name in dims:
            values = raw[name][selected]
            if not np.isfinite(values).all() or (name != "dinov2" and np.any(values < 0)):
                raise ValueError(f"Invalid numerical value in participating {name} descriptors")
    columns = base_feature_names("dinov2" in raw)
    out = np.empty((len(left),len(columns)),dtype=np.float64)
    for start in range(0,len(left),128):
        loc = slice(start,start+128)
        values = _batch(raw,left[loc],right[loc])
        out[loc] = np.column_stack([values[c] for c in columns])
    if not np.isfinite(out).all() or np.any(out < -1e-7) or np.any(out > 1+1e-7):
        raise ValueError("Invalid primitive output; inspect supplied descriptor ranges")
    return pd.DataFrame(np.clip(out,0,1),columns=columns)


TOKEN = re.compile(r"(sqrt|sq|mul|gap|mean|rel)\(([a-z][a-z0-9_]*)(?:,([a-z][a-z0-9_]*))?\)")
BINARY = {"mul":np.multiply, "gap":lambda a,b:np.abs(a-b),
          "mean":lambda a,b:(a+b)*.5, "rel":_relative}
UNARY = {"sqrt":np.sqrt, "sq":np.square}


def _compile(token, columns):
    if type(token) is not str or len(token)>120:
        raise ValueError("Invalid program token")
    if token in columns:
        return "base",token,None
    code = TOKEN.fullmatch(token)
    if code is not None:
        op,x,y = code.groups()
        if x in columns and ((op in UNARY and y is None) or (op in BINARY and y in columns)):
            return op,x,y
    raise ValueError(f"Unknown expression or operand: {token!r}")


class ProgramTransformer(TransformerMixin, BaseEstimator):
    """Finite feature selection and one-step bounded arithmetic on trusted bank columns."""

    def __init__(self, program):
        self.program = program

    @staticmethod
    def _check_frame(frame):
        if not isinstance(frame,pd.DataFrame) or not frame.columns.is_unique:
            raise ValueError("Expected a DataFrame with unique named primitive columns")
        if set(frame.columns)-set(base_feature_names(True)):
            raise ValueError("Frame contains a column outside the primitive vocabulary")
        if any(dtype.kind not in "fiu" for dtype in frame.dtypes):
            raise ValueError("Bank must contain ordinary numeric dtypes")
        vals = frame.to_numpy(dtype=np.float64)
        if not np.isfinite(vals).all() or np.any(vals<0) or np.any(vals>1):
            raise ValueError("Bank values must be finite and bounded in [0,1]")

    @staticmethod
    def _execute(frame, expression):
        op,x,y = expression
        a = frame[x].to_numpy(dtype=float)
        if op == "base":
            return a
        if op in UNARY:
            return UNARY[op](a)
        return BINARY[op](a,frame[y].to_numpy(dtype=float))

    def fit(self, X, y=None):
        self._check_frame(X)
        if type(self.program) not in (list,tuple) or not 1<=len(self.program)<=48 or not len(X):
            raise ValueError("Program requires 1–48 tokens and nonempty fitting rows")
        self.feature_names_in_ = np.asarray(X.columns,dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        kept, exprs, values = [], [], []
        for token in self.program:
            expr = _compile(token, X.columns)
            col = self._execute(X,expr)
            if np.ptp(col)<=1e-12 or any(np.array_equal(col,v) for v in values):
                continue
            kept.append(token)
            exprs.append(expr)
            values.append(col)
        if not kept:
            raise ValueError("Every proposed feature is constant on fitting rows")
        self.output_names_ = np.asarray(kept,dtype=object)
        self.expressions_ = exprs
        return self

    def transform(self, X):
        check_is_fitted(self, "expressions_")
        self._check_frame(X)
        if not np.array_equal(self.feature_names_in_, X.columns):
            raise ValueError("Primitive schema changed since fit")
        return np.column_stack([self._execute(X,e) for e in self.expressions_])

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "output_names_")
        return self.output_names_.copy()
