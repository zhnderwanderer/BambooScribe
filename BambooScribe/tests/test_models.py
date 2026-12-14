"""Small synthetic fixtures verify mechanics. They are not bamboo-slip data."""
from argparse import Namespace
from itertools import combinations
import json

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import pytest

from bambooscribe.experiment import FeatureCache, fit, test_locked as evaluate_locked
from bambooscribe.features import classic_features, preprocess
from bambooscribe.metric_learning import Kissme, symmetric_pairs
from bambooscribe.model import measure, validation_threshold


def test_image_descriptors_and_polarity(tmp_path):
    image = Image.new("L", (48, 24), color=255)
    blank = tmp_path / "blank.png"
    image.save(blank)
    ImageDraw.Draw(image).line((8, 5, 38, 20), fill=0, width=3)
    mark = tmp_path / "ink.png"
    image.save(mark)
    invert = tmp_path / "white_ink.png"
    Image.fromarray(255 - np.array(image)).save(invert)
    _, valid, mask, _ = preprocess(mark)
    assert valid.sum() == 128*64 and not mask[~valid].any()
    assert 0 < mask.sum() < valid.sum()/2
    assert np.mean(mask != preprocess(invert)[2]) < .005
    _, _, empty_mask, _ = preprocess(blank)
    assert not empty_mask.any()
    features = classic_features(mark)
    assert np.array_equal(features["hog"], classic_features(mark)["hog"])
    blank_features = classic_features(blank)
    for name, values in features.items():
        assert values.ndim == 1 and len(values) > 1 and np.isfinite(values).all()
        assert blank_features[name].shape == values.shape and np.isfinite(blank_features[name]).all()


def test_metric_is_psd_and_pair_order_independent():
    rng = np.random.default_rng(12)
    a, b = rng.normal(size=(2, 50, 8))
    y = np.arange(50) % 2
    metric = Kissme().fit(a-b, y)
    gram = metric.factor @ metric.factor.T
    assert np.linalg.eigvalsh(gram).min() >= -1e-9
    assert np.allclose(metric.distance(a-b)**2, np.einsum("ij,jk,ik->i", a-b, gram, a-b))
    np.testing.assert_allclose(symmetric_pairs(a,b,metric), symmetric_pairs(b,a,metric))
    perm = rng.permutation(len(y))
    other = Kissme().fit((b-a)[perm], y[perm])
    np.testing.assert_allclose(metric.distance(a-b), other.distance(b-a), atol=1e-7)


def test_threshold_is_frozen_and_scores_have_right_direction():
    y = np.array([0, 0, 1, 1])
    cutoff = validation_threshold(y, np.array([0.1, 0.2, 1.5, 2.0]))
    assert cutoff == 1.5
    result = measure(y, np.array([0., 0.2, 0.8, 1.]), cutoff)
    assert result["auc"] == 1 and result["frr"] == 1 and result["eer"] == 0
    assert result["balanced_accuracy"] == 0.5


def test_real_entry_points_with_synthetic_cache(tmp_path):
    rng = np.random.default_rng(7)
    ids = np.array([f"{i:04d}" for i in range(30)])
    splits = np.repeat(["train","val","test"], [14,8,8])
    writers = np.tile(["one","two"], 15)
    cache = tmp_path / "classic.npz"
    np.savez(cache, image_ids=ids, splits=splits, scribes=writers,
             **{k:rng.normal(size=(30,9)).astype(np.float32) for k in ("hog","lbp","shape","background")})
    paths = {}
    for split in ("train","val","test"):
        path = tmp_path/f"{split}.csv"
        pairs = [{"pair_id":f"p{x}-{z}", "image_a":ids[x], "image_b":ids[z],
                  "label":int(writers[x] == writers[z])} for x,z in combinations(np.flatnonzero(splits==split),2)]
        pd.DataFrame(pairs).to_csv(path, index=False)
        paths[split] = path
    args = Namespace(cache=cache, embedding=[], train_pairs=paths["train"], val_pairs=paths["val"],
                     seed=7, components=5, c=[1.0], output=tmp_path/"results")
    with pytest.raises(ValueError, match="outside"):
        FeatureCache(args).batch("val", paths["test"])
    fit(args)
    directory = args.output/"seed-7"
    lock = json.loads((directory/"locked_runs.json").read_text())
    assert lock["selected_classic"] in ("B2_hog_svm","B3_classic_svm","E2_classic_kissme_svm")
    with pytest.raises(FileExistsError):
        fit(args)
    args.evaluation, args.test_pairs = "held_out", paths["test"]
    evaluate_locked(args)
    run = "E2_classic_kissme_svm"
    model = joblib.load(directory/run/"model.joblib")
    images, a, b, _, _ = FeatureCache(args).batch("test", paths["test"])
    scores = model.score(images, a, b)
    records = pd.read_parquet(directory/"held_out"/f"{run}_predictions.parquet")
    np.testing.assert_allclose(records.score, scores, atol=1e-10)
    np.testing.assert_allclose(model.score(images, b, a), scores, atol=1e-9)
    assert np.array_equal(records.prediction, scores >= lock["models"][run]["validation"]["threshold"])
    args.output = tmp_path/"repeat"
    fit(args)
    repeat = joblib.load(args.output/"seed-7"/run/"model.joblib")
    np.testing.assert_allclose(repeat.score(images, a, b), scores, atol=1e-10)


def test_background_negative_control_ignores_black_ink_on_uniform_paper(tmp_path):
    for k, line in enumerate([(2, 2, 42, 37), (40, 8, 9, 39)]):
        pixels = np.full((128,128), 255, dtype=np.uint8)
        img = Image.fromarray(pixels)
        ImageDraw.Draw(img).line(line, fill=0, width=5)
        img.save(tmp_path/f"{k}.png")
    np.testing.assert_equal(classic_features(tmp_path/"0.png")["background"],
                            classic_features(tmp_path/"1.png")["background"])


def test_embedding_ids_are_aligned_without_using_labels(tmp_path):
    ids = np.array(["03","02","01"])
    arrays = {k:np.zeros((3,1), np.float32) for k in ("hog","lbp","shape","background")}
    base = tmp_path/"classic.npz"
    np.savez(base, image_ids=ids, splits=["train","val","test"], scribes=[], **arrays)
    outside = tmp_path/"outside.npz"
    np.savez(outside, image_ids=ids[::-1], vectors=np.array([[1],[2],[3]], np.float32))
    args = Namespace(cache=base, embedding=[f"frozen={outside}"])
    np.testing.assert_array_equal(FeatureCache(args).arrays["frozen"][:,0], [3,2,1])
    np.savez(outside, image_ids=["01","02"], vectors=np.ones((2,1)))
    with pytest.raises(ValueError, match="Missing"):
        FeatureCache(args)
