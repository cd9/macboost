"""ctypes bridge to libmacboostc.dylib (the Swift core's C ABI)."""

import ctypes
import json
import os
from pathlib import Path

import numpy as np


def _find_library() -> str:
    candidates = []
    if env := os.environ.get("MACBOOST_LIB"):
        candidates.append(Path(env))
    pkg_dir = Path(__file__).resolve().parent
    candidates.append(pkg_dir / "libmacboostc.dylib")
    # Running from a source checkout: ../../.build/release relative to python/macboost.
    repo = pkg_dir.parent.parent
    candidates.append(repo / ".build" / "release" / "libmacboostc.dylib")
    for c in candidates:
        if c.is_file():
            return str(c)
    raise OSError(
        "libmacboostc.dylib not found. Build it with `swift build -c release` "
        "(or scripts/build_python.sh to bundle it), or set MACBOOST_LIB."
    )


_c_char_pp = ctypes.POINTER(ctypes.c_char_p)
_f32_p = ctypes.POINTER(ctypes.c_float)

_lib_instance = None


class _LazyLib:
    """Defers dylib loading so `import macboost` works on any platform;
    only training/native inference require the Metal core."""

    def __getattr__(self, name):
        global _lib_instance
        if _lib_instance is None:
            if os.environ.get("MACBOOST_FORCE_PYTHON"):
                raise OSError("MACBOOST_FORCE_PYTHON is set")
            _lib_instance = ctypes.CDLL(_find_library())
            _configure(_lib_instance)
        return getattr(_lib_instance, name)


def native_available() -> bool:
    try:
        _lib.macboost_num_trees   # noqa: B018 — probe the load
        return True
    except OSError:
        return False


_lib = _LazyLib()

def _configure(_lib):
    _lib.macboost_train.restype = ctypes.c_void_p
    _lib.macboost_train.argtypes = [
        ctypes.c_char_p, _f32_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32,
        _f32_p, _f32_p, _f32_p, ctypes.c_int64, _f32_p, _c_char_pp,
    ]
    _lib.macboost_dataset_create.restype = ctypes.c_void_p
    _lib.macboost_dataset_create.argtypes = [
        ctypes.c_char_p, _f32_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_void_p, _c_char_pp,
    ]
    _lib.macboost_dataset_append.restype = ctypes.c_int32
    _lib.macboost_dataset_append.argtypes = [ctypes.c_void_p, _f32_p, ctypes.c_int64, _c_char_pp]
    _lib.macboost_train_dataset.restype = ctypes.c_void_p
    _lib.macboost_train_dataset.argtypes = [
        ctypes.c_char_p, ctypes.c_void_p, _f32_p, _f32_p, ctypes.c_void_p, _f32_p, _c_char_pp,
    ]
    _lib.macboost_select_features.restype = ctypes.c_int32
    _lib.macboost_select_features.argtypes = [
        ctypes.c_char_p, _f32_p, ctypes.c_int64, ctypes.c_int64, _f32_p, _f32_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), _f32_p,
        _c_char_pp,
    ]
    _lib.macboost_predict_contrib.restype = ctypes.c_int32
    _lib.macboost_predict_contrib.argtypes = [
        ctypes.c_void_p, _f32_p, ctypes.c_int64, ctypes.c_int64, _f32_p, _c_char_pp,
    ]
    _lib.macboost_feature_importance.restype = ctypes.c_int32
    _lib.macboost_feature_importance.argtypes = [ctypes.c_void_p, ctypes.c_int32, _f32_p]
    _lib.macboost_predict.restype = ctypes.c_int32
    _lib.macboost_predict.argtypes = [
        ctypes.c_void_p, _f32_p, ctypes.c_int64, ctypes.c_int64, _f32_p, _c_char_pp,
    ]
    _lib.macboost_save.restype = ctypes.c_int32
    _lib.macboost_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p, _c_char_pp]
    _lib.macboost_load.restype = ctypes.c_void_p
    _lib.macboost_load.argtypes = [ctypes.c_char_p, _c_char_pp]
    _lib.macboost_serialize.restype = ctypes.c_void_p   # char* we must free ourselves
    _lib.macboost_serialize.argtypes = [ctypes.c_void_p, _c_char_pp]
    _lib.macboost_deserialize.restype = ctypes.c_void_p
    _lib.macboost_deserialize.argtypes = [ctypes.c_char_p, _c_char_pp]
    _lib.macboost_fold.restype = ctypes.c_int32
    _lib.macboost_fold.argtypes = [ctypes.c_void_p, ctypes.c_float, _f32_p,
                                   ctypes.c_int64, _c_char_pp]
    _lib.macboost_calibration.restype = ctypes.c_int64
    _lib.macboost_calibration.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
                                          _f32_p, ctypes.c_int64]
    _lib.macboost_set_projection.restype = ctypes.c_int32
    _lib.macboost_set_projection.argtypes = [ctypes.c_void_p, ctypes.c_char_p, _c_char_pp]
    _lib.macboost_projection.restype = ctypes.c_void_p
    _lib.macboost_projection.argtypes = [ctypes.c_void_p]
    for name in ("macboost_num_trees", "macboost_num_features", "macboost_best_iteration",
                 "macboost_num_classes", "macboost_input_width"):
        fn = getattr(_lib, name)
        fn.restype = ctypes.c_int64
        fn.argtypes = [ctypes.c_void_p]
    _lib.macboost_warnings.restype = ctypes.c_void_p   # char* we must free ourselves
    _lib.macboost_warnings.argtypes = [ctypes.c_void_p]
    _lib.macboost_free.restype = None
    _lib.macboost_free.argtypes = [ctypes.c_void_p]
    _lib.macboost_free_string.restype = None
    _lib.macboost_free_string.argtypes = [ctypes.c_char_p]


class MacBoostError(RuntimeError):
    pass


def _take_error(err: ctypes.c_char_p) -> str:
    msg = err.value.decode() if err.value else "unknown error"
    # err.value copies the bytes; free the C string.
    _lib.macboost_free_string(err)
    return msg


def _feature_major(X) -> tuple[np.ndarray, int, int]:
    """(n, f) array-like -> contiguous feature-major float32 + (rows, cols)."""
    a = np.asarray(X, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError(f"X must be 2-dimensional, got shape {a.shape}")
    rows, cols = a.shape
    return np.ascontiguousarray(a.T), rows, cols


def _f32(a: np.ndarray) -> "ctypes._Pointer":
    return a.ctypes.data_as(_f32_p)


class _Handle:
    """Owns a booster handle and frees it on GC."""

    def __init__(self, ptr: int):
        self.ptr = ptr

    def __del__(self):
        if getattr(self, "ptr", None):
            _lib.macboost_free(self.ptr)
            self.ptr = None

    # pickle / deepcopy carry the model bytes, never the raw pointer.
    def __reduce__(self):
        return (_Handle._restore, (to_bytes(self),))

    @staticmethod
    def _restore(blob):
        return from_bytes(blob)


class Dataset:
    """A matrix binned in row chunks, so the raw floats never exist whole.
    X needs only .shape and row slicing (a memmap, a lazy view). Pass
    reference= to bin a validation set with the training set's edges."""

    def __init__(self, X, max_bin=256, categorical_features=None, reference=None,
                 chunk_rows=1 << 18):
        self.rows, self.cols = X.shape
        err = ctypes.c_char_p()
        if reference is None:
            cfg = {"num_bins": max_bin,
                   "categorical_features": list(categorical_features or [])}
            # the rows fit() takes its quantiles from
            s = np.ascontiguousarray(X[::max(1, self.rows // 200_000)], dtype=np.float32)
            self.ptr = _lib.macboost_dataset_create(
                json.dumps(cfg).encode(), _f32(s), len(s), self.cols, self.rows,
                None, ctypes.byref(err))
        else:
            self.ptr = _lib.macboost_dataset_create(
                None, None, 0, self.cols, self.rows, reference.ptr, ctypes.byref(err))
        if not self.ptr:
            raise MacBoostError(_take_error(err))
        for i in range(0, self.rows, chunk_rows):
            c = np.ascontiguousarray(X[i:i + chunk_rows], dtype=np.float32)
            if _lib.macboost_dataset_append(self.ptr, _f32(c), len(c), ctypes.byref(err)):
                raise MacBoostError(_take_error(err))

    def __del__(self):
        if getattr(self, "ptr", None):
            _lib.macboost_free(self.ptr)
            self.ptr = None


def train(config: dict, X, y, eval_set=None, sample_weight=None) -> _Handle:
    binned = isinstance(X, Dataset)
    if binned:
        rows, cols = X.rows, X.cols
    # Row-major fast path: numpy's native layout goes straight through the
    # ABI with no transpose copy (the core strides over it during binning).
    # Warm starts still need the feature-major layout for seed predictions.
    elif "init_model" in config:
        Xf, rows, cols = _feature_major(X)
        layout = 0
    else:
        a = np.asarray(X, dtype=np.float32)
        if a.ndim != 2:
            raise ValueError(f"X must be 2-dimensional, got shape {a.shape}")
        Xf = np.ascontiguousarray(a)          # no-op if already C-contiguous f32
        rows, cols = a.shape
        layout = 1
    ya = np.ascontiguousarray(np.asarray(y, dtype=np.float32).ravel())
    if ya.shape[0] != rows:
        raise ValueError(f"y has {ya.shape[0]} rows, X has {rows}")
    w_ptr = None
    if sample_weight is not None:
        wa = np.ascontiguousarray(np.asarray(sample_weight, dtype=np.float32).ravel())
        if wa.shape[0] != rows:
            raise ValueError(f"sample_weight has {wa.shape[0]} rows, X has {rows}")
        w_ptr = _f32(wa)

    xv_ptr, yv_ptr, vrows = None, None, 0
    if eval_set is not None:
        Xv, yv = eval_set
        if binned:
            vrows, vcols = Xv.rows, Xv.cols
        else:
            Xvf, vrows, vcols = _feature_major(Xv)
        if vcols != cols:
            raise ValueError("eval_set feature count differs from X")
        yva = np.ascontiguousarray(np.asarray(yv, dtype=np.float32).ravel())
        if yva.shape[0] != vrows:
            raise ValueError("eval_set X/y row mismatch")
        xv_ptr, yv_ptr = Xv.ptr if binned else _f32(Xvf), _f32(yva)

    err = ctypes.c_char_p()
    if binned:
        ptr = _lib.macboost_train_dataset(
            json.dumps(config).encode(), X.ptr, _f32(ya), w_ptr, xv_ptr, yv_ptr,
            ctypes.byref(err),
        )
    else:
        ptr = _lib.macboost_train(
            json.dumps(config).encode(), _f32(Xf), rows, cols, layout, _f32(ya), w_ptr,
            xv_ptr, vrows, yv_ptr, ctypes.byref(err),
        )
    if not ptr:
        raise MacBoostError(_take_error(err))
    return _Handle(ptr)


def select_features(config: dict, X, y, sample_weight=None,
                    rounds: int = 20, trees: int = 0, alpha: float = 0.05,
                    seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boruta shadow selection in the native core. Returns (hits, decision,
    gain_ratio) where decision is 2=confirmed, 1=tentative, 0=rejected."""
    Xf, rows, cols = _feature_major(X)
    ya = np.ascontiguousarray(np.asarray(y, dtype=np.float32).ravel())
    if ya.shape[0] != rows:
        raise ValueError(f"y has {ya.shape[0]} rows, X has {rows}")
    w_ptr = None
    if sample_weight is not None:
        wa = np.ascontiguousarray(np.asarray(sample_weight, dtype=np.float32).ravel())
        if wa.shape[0] != rows:
            raise ValueError(f"sample_weight has {wa.shape[0]} rows, X has {rows}")
        w_ptr = _f32(wa)
    hits = np.empty(cols, dtype=np.int32)
    decision = np.empty(cols, dtype=np.int32)
    ratio = np.empty(cols, dtype=np.float32)
    err = ctypes.c_char_p()
    rc = _lib.macboost_select_features(
        json.dumps(config).encode(), _f32(Xf), rows, cols, _f32(ya), w_ptr,
        rounds, trees, alpha, seed,
        hits.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        decision.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        _f32(ratio), ctypes.byref(err))
    if rc != 0:
        raise MacBoostError(_take_error(err))
    return hits, decision, ratio


def predict(handle: _Handle, X) -> np.ndarray:
    Xf, rows, cols = _feature_major(X)
    k = _lib.macboost_num_classes(handle.ptr)
    out = np.empty(rows * k, dtype=np.float32)
    err = ctypes.c_char_p()
    rc = _lib.macboost_predict(handle.ptr, _f32(Xf), rows, cols, _f32(out),
                               ctypes.byref(err))
    if rc != 0:
        raise MacBoostError(_take_error(err))
    return out.reshape(rows, k) if k > 1 else out


def predict_contrib(handle: _Handle, X) -> np.ndarray:
    Xf, rows, cols = _feature_major(X)
    k = _lib.macboost_num_classes(handle.ptr)
    f = _lib.macboost_num_features(handle.ptr)     # tree width (projected space)
    out = np.empty(rows * k * (f + 1), dtype=np.float32)
    err = ctypes.c_char_p()
    rc = _lib.macboost_predict_contrib(handle.ptr, _f32(Xf), rows, cols,
                                       _f32(out), ctypes.byref(err))
    if rc != 0:
        raise MacBoostError(_take_error(err))
    return out.reshape(rows, k * (f + 1))


def feature_importance(handle: _Handle, importance_type: str) -> np.ndarray:
    n = _lib.macboost_num_features(handle.ptr)
    out = np.empty(n, dtype=np.float32)
    t = 1 if importance_type == "split" else 0
    if _lib.macboost_feature_importance(handle.ptr, t, _f32(out)) != 0:
        raise MacBoostError("feature_importance failed")
    return out


def save(handle: _Handle, path: str) -> None:
    err = ctypes.c_char_p()
    if _lib.macboost_save(handle.ptr, str(path).encode(), ctypes.byref(err)) != 0:
        raise MacBoostError(_take_error(err))


def load(path: str) -> _Handle:
    err = ctypes.c_char_p()
    ptr = _lib.macboost_load(str(path).encode(), ctypes.byref(err))
    if not ptr:
        raise MacBoostError(_take_error(err))
    return _Handle(ptr)


def to_bytes(handle: _Handle) -> bytes:
    """The model as UTF-8 JSON, byte-identical to what save() writes."""
    err = ctypes.c_char_p()
    ptr = _lib.macboost_serialize(handle.ptr, ctypes.byref(err))
    if not ptr:
        raise MacBoostError(_take_error(err))
    data = ctypes.string_at(ptr)
    _lib.macboost_free_string(ctypes.cast(ptr, ctypes.c_char_p))
    return data


def from_bytes(data: bytes) -> _Handle:
    err = ctypes.c_char_p()
    ptr = _lib.macboost_deserialize(bytes(data), ctypes.byref(err))
    if not ptr:
        raise MacBoostError(_take_error(err))
    return _Handle(ptr)


def warnings_of(handle: _Handle) -> list[str]:
    ptr = _lib.macboost_warnings(handle.ptr)
    if not ptr:
        return []
    text = ctypes.string_at(ptr).decode()
    _lib.macboost_free_string(ctypes.cast(ptr, ctypes.c_char_p))
    return text.splitlines()


def num_trees(handle: _Handle) -> int:
    return _lib.macboost_num_trees(handle.ptr)


def num_features(handle: _Handle) -> int:
    return _lib.macboost_num_features(handle.ptr)


def best_iteration(handle: _Handle) -> int:
    return _lib.macboost_best_iteration(handle.ptr)


def fold(handle: _Handle, scale: float, offset: np.ndarray) -> None:
    off = np.ascontiguousarray(offset, dtype=np.float32).ravel()
    err = ctypes.c_char_p()
    if _lib.macboost_fold(handle.ptr, float(scale), _f32(off), off.size,
                          ctypes.byref(err)) != 0:
        raise MacBoostError(_take_error(err))


def calibration(handle: _Handle) -> dict | None:
    k = max(1, _lib.macboost_num_classes(handle.ptr))
    scale = ctypes.c_float()
    off = np.zeros(k, dtype=np.float32)
    folds = _lib.macboost_calibration(handle.ptr, ctypes.byref(scale), _f32(off), k)
    if folds <= 0:
        return None
    return {"scale": float(scale.value), "offset": off.astype(np.float64).tolist(),
            "folds": int(folds)}


def set_projection(handle: _Handle, proj_dict) -> None:
    err = ctypes.c_char_p()
    payload = json.dumps(proj_dict).encode() if proj_dict is not None else b""
    if _lib.macboost_set_projection(handle.ptr, payload, ctypes.byref(err)) != 0:
        raise MacBoostError(_take_error(err))


def projection(handle: _Handle):
    ptr = _lib.macboost_projection(handle.ptr)
    if not ptr:
        return None
    text = ctypes.cast(ptr, ctypes.c_char_p).value.decode()
    _lib.macboost_free_string(ctypes.cast(ptr, ctypes.c_char_p))
    return json.loads(text)


def input_width(handle: _Handle) -> int:
    return _lib.macboost_input_width(handle.ptr)
