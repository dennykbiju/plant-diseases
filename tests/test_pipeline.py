import io
import json
import threading
import urllib.error
import urllib.request
from http.server import HTTPServer
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import app
from src import data, train
from src.infer import Predictor
from src.model import MODELS, save_npz
from tests.synthetic import make_folder


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    root = tmp_path_factory.mktemp("leaves")
    make_folder(root)
    return root


@pytest.fixture(scope="module")
def loaded(folder):
    return data.load_dataset(folder, 48)


@pytest.fixture(scope="module")
def trained(folder, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    train.run(folder, out, epochs=2, size=32, batch=16, log=lambda m: None)
    return out


def png_bytes(size=40):
    buffer = io.BytesIO()
    Image.fromarray(np.random.default_rng(1).integers(0, 255, (size, size, 3), dtype=np.uint8)).save(
        buffer, format="PNG")
    return buffer.getvalue()


def test_loader_counts_bad_and_repeated_files(loaded):
    assert loaded["unreadable"] == 1
    assert loaded["exact_duplicates"] == 1
    assert len(loaded["classes"]) == 5
    assert loaded["X"].shape[1:] == (48, 48, 3)


def test_mirrored_copies_share_a_group(loaded):
    groups = data.group_duplicates(loaded["X"], loaded["y"])
    by_path = dict(zip(loaded["paths"], groups))
    for path, group in by_path.items():
        if path.endswith("_flip.png"):
            assert by_path[path.replace("_flip", "")] == group
    assert len(set(groups)) >= 0.9 * (len(groups) - 20)  # unrelated images stay apart


def test_rotated_copy_and_other_class_handling():
    rng = np.random.default_rng(0)
    images = rng.integers(0, 255, (6, 48, 48, 3), dtype=np.uint8)
    images = np.concatenate([images, np.rot90(images[:1], 1, (1, 2)), images[:1]])
    labels = np.array([0, 0, 0, 0, 0, 0, 0, 1])  # last image is a copy but has another class
    groups = data.group_duplicates(images, labels)
    assert groups[0] == groups[6]  # rotated copy, same class
    assert groups[7] != groups[0]  # same pixels but another class are never linked
    assert len(set(groups[:6])) == 6


def test_split_keeps_groups_apart_and_covers_everything(loaded):
    groups = data.group_duplicates(loaded["X"], loaded["y"])
    train_idx, val_idx, test_idx = data.split(loaded["y"], groups)
    everything = np.concatenate([train_idx, val_idx, test_idx])
    assert sorted(everything) == list(range(len(groups)))
    assert not set(groups[train_idx]) & set(groups[test_idx])
    assert not set(groups[val_idx]) & set(groups[test_idx])


def test_missing_folder_message(tmp_path):
    with pytest.raises(FileNotFoundError):
        data.load_dataset(tmp_path / "nothing")


@pytest.mark.parametrize("name", ["plain", "resnet"])
def test_numpy_inference_matches_torch(name, tmp_path):
    torch.manual_seed(0)
    model = MODELS[name](5)
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.running_mean.normal_()
            module.running_var.uniform_(0.5, 2)
            module.weight.data.normal_(1, 0.3)
            module.bias.data.normal_(0, 0.3)
    model.eval()
    save_npz(tmp_path / "m.npz", model, list("abcde"), 32, [0.4] * 3, [0.2] * 3, 0.9)
    x = torch.randn(3, 3, 32, 32)
    with torch.no_grad():
        expected = model(x).numpy()
    np.testing.assert_allclose(Predictor(tmp_path / "m.npz").logits(x.numpy()), expected,
                               rtol=1e-3, atol=1e-3)


def test_training_writes_all_outputs(trained):
    metrics = json.loads((trained / "metrics.json").read_text())
    assert metrics["selected_model"] in ("plain", "resnet")
    assert 0.3 <= metrics["abstention"]["threshold"] <= 1
    for name in ("model.npz", "learning_curves.png", "confusion_matrix.png", "history_plain.json"):
        assert (trained / name).exists()


def test_predictor_on_bytes(trained):
    result = Predictor(trained / "model.npz").predict_bytes(png_bytes())
    assert len(result["top"]) == 3
    assert abs(sum(t["prob"] for t in result["top"])) <= 1.0001
    with pytest.raises(ValueError):
        Predictor(trained / "model.npz").predict_bytes(b"not an image")


def test_web_app_end_to_end(trained):
    server = HTTPServer(("127.0.0.1", 0), app.make_handler(Predictor(trained / "model.npz")))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        assert "Educational project only" in opener.open(url).read().decode()
        good = opener.open(urllib.request.Request(url + "/predict", png_bytes(), method="POST"))
        assert "top" in json.loads(good.read())
        with pytest.raises(urllib.error.HTTPError) as error:
            opener.open(urllib.request.Request(url + "/predict", b"junk", method="POST"))
        assert error.value.code == 400
    finally:
        server.shutdown()
