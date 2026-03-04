import os
import torch

from ultralytics import RTDETR

try:
    import yaml  # PyYAML
except ImportError as e:
    raise SystemExit("PyYAML manquant. Installe-le: pip install pyyaml") from e


MODEL_YAML = r"ultralytics/cfg/models/custom/yolov8n_yolo_neck_rtdetr_head.yaml"
DATA_YAML = r"D:\travail\dataset\data.yaml"


def _load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _device():
    if torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


def check_files(data_yaml: str):
    d = _load_yaml(data_yaml)

    # Ultralytics data.yaml can be either:
    # - {path, train, val, names/nc}
    # - {train, val} absolute/relative
    base = d.get("path", "")
    train = d.get("train", None)
    val = d.get("val", None)

    print("[data.yaml] path =", base)
    print("[data.yaml] train =", train)
    print("[data.yaml] val   =", val)
    print("[data.yaml] nc    =", d.get("nc", None))
    print("[data.yaml] names =", d.get("names", None))

    # Don't hard fail on different formats, just sanity-check existence when possible.
    def _maybe_join(p):
        if not p:
            return None
        if os.path.isabs(p):
            return p
        if base:
            return os.path.join(base, p)
        return os.path.abspath(p)

    for k in ("train", "val"):
        p = _maybe_join(d.get(k))
        if p is None:
            print(f"[warn] data.yaml missing '{k}'")
        else:
            exists = os.path.exists(p)
            print(f"[check] {k} resolved -> {p} (exists={exists})")


def build_and_forward():
    dev = _device()
    print("[env] device =", dev)

    model = RTDETR(MODEL_YAML)
    model.model.to(dev)
    model.model.eval()

    # Fake input (NCHW)
    x = torch.randn(1, 3, 640, 640, device=dev)
    with torch.no_grad():
        y = model.model(x)

    # Output type varies depending on head; print a lightweight summary.
    print("[forward] output type:", type(y))
    if isinstance(y, (list, tuple)):
        print("[forward] len:", len(y))
        for i, t in enumerate(y[:5]):
            if torch.is_tensor(t):
                print(f"  - y[{i}] tensor shape={tuple(t.shape)} dtype={t.dtype} device={t.device}")
            else:
                print(f"  - y[{i}] type={type(t)}")
    elif torch.is_tensor(y):
        print("[forward] tensor shape:", tuple(y.shape), "dtype=", y.dtype, "device=", y.device)
    elif isinstance(y, dict):
        print("[forward] dict keys:", list(y.keys()))
        for k, v in list(y.items())[:8]:
            if torch.is_tensor(v):
                print(f"  - {k}: shape={tuple(v.shape)}")
            else:
                print(f"  - {k}: type={type(v)}")
    else:
        print("[forward] repr:", repr(y)[:300])


def tiny_train_step():
    """
    Runs a minimal train to catch:
    - dataloader issues
    - loss/criterion wiring issues
    - shape mismatch inside decoder/head
    """
    model = RTDETR(MODEL_YAML)

    # Very small run: 1 epoch, 1 batch, no checkpoint overhead.
    results = model.train(
        data=DATA_YAML,
        imgsz=640,
        epochs=1,
        batch=2,
        device=0 if torch.cuda.is_available() else "cpu",
        workers=0,          # remove multi-worker issues during smoke test
        amp=False,          # simpler for debugging
        plots=False,
        val=False,          # skip validation to go faster
        save=False,         # don't write weights
        verbose=True,
        project="runs/smoke",
        name="hybrid_rtdetr_smoke",
        patience=0,
        fraction=0.01,      # train on 1% of data if supported
    )
    print("[train] done. results:", results)


if __name__ == "__main__":
    print("== Smoke test: data.yaml ==")
    check_files(DATA_YAML)

    print("\n== Smoke test: build + forward ==")
    build_and_forward()

    print("\n== Smoke test: tiny train ==")
    tiny_train_step()