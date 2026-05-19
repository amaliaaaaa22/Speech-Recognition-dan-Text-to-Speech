from __future__ import annotations

from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import joblib
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
DATA_DIR = BASE_DIR / "data"
DATASET_DIR = DATA_DIR / "dataset"
RECORDINGS_DIR = DATA_DIR / "recordings"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODEL_PATH = MODELS_DIR / "asr_flower_model.joblib"
FEATURE_CACHE_PATH = MODELS_DIR / "asr_feature_cache.joblib"

SAMPLE_RATE = 16_000
MIN_DURATION_SECONDS = 0.6
MAX_DURATION_SECONDS = 2.8
N_MFCC = 20
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
FEATURE_CACHE_VERSION = f"mfcc:{SAMPLE_RATE}:{N_MFCC}:{MIN_DURATION_SECONDS}:{MAX_DURATION_SECONDS}:v1"
UPLOAD_CHUNK_SIZE = 1024 * 1024

FLOWERS = {
    "mawar": {"display": "Mawar", "scientific": "Rosa"},
    "melati": {"display": "Melati", "scientific": "Jasminum sambac"},
    "anggrek": {"display": "Anggrek", "scientific": "Orchidaceae"},
    "tulip": {"display": "Tulip", "scientific": "Tulipa"},
    "matahari": {"display": "Matahari", "scientific": "Helianthus annuus"},
    "teratai": {"display": "Teratai", "scientific": "Nymphaea"},
    "dahlia": {"display": "Dahlia", "scientific": "Dahlia"},
    "alamanda": {"display": "Alamanda", "scientific": "Allamanda cathartica"},
    "azalea": {"display": "Azalea", "scientific": "Rhododendron"},
    "lily": {"display": "Lily", "scientific": "Lilium"},
}

TTS_VOICES = {
    "female": "id-ID-GadisNeural",
    "male": "id-ID-ArdiNeural",
}

TTS_RATES = {
    "slow": "-30%",
    "normal": "+0%",
    "fast": "+30%",
}

_model_cache: dict[str, Any] = {"mtime_ns": None, "payload": None}


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=800)
    gender: Literal["female", "male"] = "female"
    speed: Literal["slow", "normal", "fast"] = "normal"


app = FastAPI(
    title="ASR dan TTS Bunga Indonesia",
    description="Aplikasi web untuk pengenalan 10 nama bunga dan text-to-speech Bahasa Indonesia.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def ensure_directories() -> None:
    for directory in [DATASET_DIR, RECORDINGS_DIR, MODELS_DIR, OUTPUTS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    for label in FLOWERS:
        (DATASET_DIR / label).mkdir(parents=True, exist_ok=True)


ensure_directories()
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/outputs", StaticFiles(directory=OUTPUTS_DIR), name="outputs")


def import_librosa():
    try:
        import librosa
    except Exception as exc:  # pragma: no cover - dependency guidance for runtime
        raise HTTPException(
            status_code=500,
            detail=f"Library librosa belum siap. Jalankan `pip install -r requirements.txt`. Detail: {exc}",
        ) from exc
    return librosa


def list_audio_files(label: str) -> list[Path]:
    label_dir = DATASET_DIR / label
    if not label_dir.exists():
        return []
    return sorted(
        path
        for path in label_dir.iterdir()
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    )


def dataset_counts() -> dict[str, int]:
    return {label: len(list_audio_files(label)) for label in FLOWERS}


def make_pipeline():
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "svc",
                SVC(
                    kernel="rbf",
                    C=10,
                    gamma="scale",
                    probability=True,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def mfcc_preview(mfcc: np.ndarray, max_frames: int = 140) -> list[list[float]]:
    if mfcc.shape[1] > max_frames:
        indexes = np.linspace(0, mfcc.shape[1] - 1, max_frames).astype(int)
        mfcc = mfcc[:, indexes]
    return np.round(mfcc, 3).tolist()


def extract_mfcc_features(audio_path: Path) -> tuple[np.ndarray, list[list[float]], float]:
    librosa = import_librosa()
    y, sr = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True)
    if y.size == 0:
        raise ValueError("Audio kosong atau tidak dapat dibaca.")

    y, _ = librosa.effects.trim(y, top_db=25)
    if y.size == 0:
        raise ValueError("Audio terlalu sunyi untuk diproses.")

    max_amplitude = float(np.max(np.abs(y)))
    if max_amplitude > 0:
        y = y / max_amplitude

    min_samples = int(MIN_DURATION_SECONDS * sr)
    max_samples = int(MAX_DURATION_SECONDS * sr)
    if len(y) < min_samples:
        y = np.pad(y, (0, min_samples - len(y)))
    if len(y) > max_samples:
        y = y[:max_samples]

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=512,
        hop_length=160,
        n_mels=40,
    )

    if mfcc.shape[1] >= 3:
        width = min(9, mfcc.shape[1] if mfcc.shape[1] % 2 else mfcc.shape[1] - 1)
        width = max(3, width)
        delta = librosa.feature.delta(mfcc, width=width)
    else:
        delta = np.zeros_like(mfcc)

    feature_vector = np.concatenate(
        [
            mfcc.mean(axis=1),
            mfcc.std(axis=1),
            delta.mean(axis=1),
            delta.std(axis=1),
        ]
    ).astype(np.float32)
    duration = round(len(y) / sr, 3)
    return feature_vector, mfcc_preview(mfcc), duration


def relative_cache_key(path: Path) -> str:
    return path.relative_to(BASE_DIR).as_posix()


def load_feature_cache() -> dict:
    if not FEATURE_CACHE_PATH.exists():
        return {"version": FEATURE_CACHE_VERSION, "items": {}}

    try:
        cache = joblib.load(FEATURE_CACHE_PATH)
    except Exception:
        return {"version": FEATURE_CACHE_VERSION, "items": {}}

    if cache.get("version") != FEATURE_CACHE_VERSION:
        return {"version": FEATURE_CACHE_VERSION, "items": {}}
    cache.setdefault("items", {})
    return cache


def save_feature_cache(cache: dict) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(cache, FEATURE_CACHE_PATH)


def extract_cached_feature(audio_path: Path, cache: dict) -> tuple[np.ndarray, bool]:
    key = relative_cache_key(audio_path)
    stat = audio_path.stat()
    cached = cache["items"].get(key)

    if (
        cached
        and cached.get("mtime_ns") == stat.st_mtime_ns
        and cached.get("size") == stat.st_size
    ):
        return np.asarray(cached["feature_vector"], dtype=np.float32), True

    feature_vector, _, _ = extract_mfcc_features(audio_path)
    cache["items"][key] = {
        "mtime_ns": stat.st_mtime_ns,
        "size": stat.st_size,
        "feature_vector": feature_vector,
    }
    return feature_vector, False


def load_model_payload() -> dict:
    stat = MODEL_PATH.stat()
    if _model_cache["payload"] is None or _model_cache["mtime_ns"] != stat.st_mtime_ns:
        _model_cache["payload"] = joblib.load(MODEL_PATH)
        _model_cache["mtime_ns"] = stat.st_mtime_ns
    return _model_cache["payload"]


def safe_audio_suffix(filename: str | None) -> str:
    suffix = Path(filename or "").suffix.lower()
    if suffix in AUDIO_EXTENSIONS:
        return suffix
    return ".wav"


async def save_upload(upload: UploadFile, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    total_bytes = 0

    with destination.open("wb") as output:
        while True:
            chunk = await upload.read(UPLOAD_CHUNK_SIZE)
            if not chunk:
                break
            total_bytes += len(chunk)
            output.write(chunk)

    if total_bytes == 0:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="File audio kosong.")

    return destination


async def save_dataset_sample(label: str, upload: UploadFile) -> dict:
    filename = (
        f"{label}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_"
        f"{uuid4().hex[:8]}{safe_audio_suffix(upload.filename)}"
    )
    destination = DATASET_DIR / label / filename
    await save_upload(upload, destination)

    try:
        _, mfcc, duration = extract_mfcc_features(destination)
    except Exception as exc:
        destination.unlink(missing_ok=True)
        raise ValueError(str(exc)) from exc

    return {
        "label": label,
        "display": FLOWERS[label]["display"],
        "filename": filename,
        "duration": duration,
        "mfcc": mfcc,
    }


def model_metadata() -> dict | None:
    if not MODEL_PATH.exists():
        return None
    try:
        payload = load_model_payload()
    except Exception:
        return {"available": False, "error": "Model tersimpan tidak dapat dibaca."}

    metadata = payload.get("metadata", {})
    return {
        "available": True,
        "trained_at": metadata.get("trained_at"),
        "labels": metadata.get("labels", []),
        "sample_count": metadata.get("sample_count", 0),
        "accuracy": metadata.get("accuracy"),
        "method": metadata.get("method", "MFCC + SVM"),
        "uses_external_api": False,
    }


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict:
    return {"status": "ok", "app": "ASR dan TTS Bunga Indonesia"}


@app.get("/api/flowers")
async def flowers() -> dict:
    return {"flowers": FLOWERS}


@app.get("/api/asr/status")
async def asr_status() -> dict:
    return {
        "labels": FLOWERS,
        "counts": dataset_counts(),
        "model": model_metadata(),
        "mode": "local_dataset",
        "uses_external_api": False,
    }


@app.post("/api/dataset/sample")
async def add_dataset_sample(
    label: str = Form(...),
    audio: UploadFile = File(...),
) -> dict:
    if label not in FLOWERS:
        raise HTTPException(status_code=400, detail="Label bunga tidak dikenal.")

    try:
        sample = await save_dataset_sample(label, audio)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Audio tidak valid: {exc}") from exc

    return {
        "saved": True,
        "label": label,
        "display": FLOWERS[label]["display"],
        "filename": sample["filename"],
        "duration": sample["duration"],
        "count": len(list_audio_files(label)),
        "counts": dataset_counts(),
        "mfcc": sample["mfcc"],
    }


@app.post("/api/dataset/upload")
async def upload_dataset_samples(
    label: str = Form(...),
    audios: list[UploadFile] = File(...),
) -> dict:
    if label not in FLOWERS:
        raise HTTPException(status_code=400, detail="Label bunga tidak dikenal.")
    if not audios:
        raise HTTPException(status_code=400, detail="Pilih minimal satu file audio.")

    saved_samples: list[dict] = []
    failed_files: list[dict] = []

    for audio in audios:
        try:
            saved_samples.append(await save_dataset_sample(label, audio))
        except Exception as exc:
            failed_files.append(
                {
                    "filename": audio.filename or "audio",
                    "reason": str(exc),
                }
            )

    if not saved_samples:
        raise HTTPException(
            status_code=400,
            detail="Tidak ada file audio valid yang dapat masuk ke dataset.",
        )

    latest_sample = saved_samples[-1]
    return {
        "saved": True,
        "label": label,
        "display": FLOWERS[label]["display"],
        "saved_count": len(saved_samples),
        "failed_count": len(failed_files),
        "failed_files": failed_files,
        "count": len(list_audio_files(label)),
        "counts": dataset_counts(),
        "mfcc": latest_sample["mfcc"],
        "latest_duration": latest_sample["duration"],
    }


@app.post("/api/asr/train")
async def train_asr() -> dict:
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split

    X: list[np.ndarray] = []
    y: list[str] = []
    failed_files: list[str] = []
    feature_cache = load_feature_cache()
    valid_cache_keys: set[str] = set()
    cache_updated = False
    reused_feature_count = 0

    for label in FLOWERS:
        for path in list_audio_files(label):
            valid_cache_keys.add(relative_cache_key(path))
            try:
                feature_vector, from_cache = extract_cached_feature(path, feature_cache)
            except Exception:
                failed_files.append(str(path.relative_to(BASE_DIR)))
                continue
            cache_updated = cache_updated or not from_cache
            reused_feature_count += int(from_cache)
            X.append(feature_vector)
            y.append(label)

    if len(set(y)) < 2:
        raise HTTPException(
            status_code=400,
            detail="Dataset minimal harus berisi 2 label berbeda. Untuk hasil baik, rekam 30-50 sampel per bunga.",
        )

    X_array = np.vstack(X)
    y_array = np.array(y)
    counts = Counter(y)
    n_classes = len(counts)
    sample_count = len(y_array)
    accuracy: float | None = None

    test_count = max(n_classes, int(round(sample_count * 0.25)))
    can_evaluate = (
        min(counts.values()) >= 2
        and sample_count >= n_classes * 2
        and sample_count - test_count >= n_classes
    )

    if can_evaluate:
        X_train, X_test, y_train, y_test = train_test_split(
            X_array,
            y_array,
            test_size=test_count,
            random_state=42,
            stratify=y_array,
        )
        eval_pipeline = make_pipeline()
        eval_pipeline.fit(X_train, y_train)
        y_pred = eval_pipeline.predict(X_test)
        accuracy = round(float(accuracy_score(y_test, y_pred)), 4)

    pipeline = make_pipeline()
    pipeline.fit(X_array, y_array)

    metadata = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "labels": sorted(counts.keys()),
        "label_counts": dict(sorted(counts.items())),
        "sample_count": sample_count,
        "accuracy": accuracy,
        "method": "MFCC mean/std + delta + SVM RBF",
        "sample_rate": SAMPLE_RATE,
        "n_mfcc": N_MFCC,
        "failed_files": failed_files,
        "uses_external_api": False,
        "reused_feature_count": reused_feature_count,
    }

    stale_keys = set(feature_cache["items"]) - valid_cache_keys
    if stale_keys:
        for key in stale_keys:
            feature_cache["items"].pop(key, None)
        cache_updated = True

    if cache_updated:
        save_feature_cache(feature_cache)

    payload = {"pipeline": pipeline, "metadata": metadata}
    joblib.dump(payload, MODEL_PATH)
    _model_cache["payload"] = payload
    _model_cache["mtime_ns"] = MODEL_PATH.stat().st_mtime_ns

    return {
        "trained": True,
        "metadata": metadata,
        "message": "Model ASR berhasil dilatih.",
    }


@app.post("/api/asr/predict")
async def predict_asr(audio: UploadFile = File(...)) -> dict:
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=400, detail="Model belum dilatih. Latih model ASR terlebih dahulu.")

    filename = f"infer_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}.wav"
    destination = RECORDINGS_DIR / filename
    await save_upload(audio, destination)

    try:
        feature_vector, mfcc, duration = extract_mfcc_features(destination)
        payload = load_model_payload()
        pipeline = payload["pipeline"]
        probabilities = pipeline.predict_proba([feature_vector])[0]
        classes = list(pipeline.named_steps["svc"].classes_)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Inferensi gagal: {exc}") from exc

    ranked_indexes = np.argsort(probabilities)[::-1]
    best_index = int(ranked_indexes[0])
    label = str(classes[best_index])
    confidence = round(float(probabilities[best_index]), 4)

    top_predictions = [
        {
            "label": str(classes[index]),
            "display": FLOWERS[str(classes[index])]["display"],
            "confidence": round(float(probabilities[index]), 4),
        }
        for index in ranked_indexes[:5]
    ]

    return {
        "label": label,
        "display": FLOWERS[label]["display"],
        "scientific": FLOWERS[label]["scientific"],
        "confidence": confidence,
        "top_predictions": top_predictions,
        "duration": duration,
        "mfcc": mfcc,
        "audio_file": filename,
    }


@app.post("/api/tts/synthesize")
async def synthesize_tts(request: TTSRequest) -> dict:
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Teks tidak boleh kosong.")

    try:
        import edge_tts
    except Exception as exc:  # pragma: no cover - dependency guidance for runtime
        raise HTTPException(
            status_code=500,
            detail=f"Library edge-tts belum siap. Jalankan `pip install -r requirements.txt`. Detail: {exc}",
        ) from exc

    filename = f"tts_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}.mp3"
    destination = OUTPUTS_DIR / filename
    voice = TTS_VOICES[request.gender]
    rate = TTS_RATES[request.speed]

    try:
        communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
        await communicate.save(str(destination))
        if not destination.exists() or destination.stat().st_size == 0:
            raise RuntimeError("File audio TTS kosong.")
    except Exception as exc:
        destination.unlink(missing_ok=True)
        raise HTTPException(
            status_code=502,
            detail=f"TTS gagal dibuat. Pastikan koneksi internet aktif. Detail: {exc}",
        ) from exc

    return {
        "audio_url": f"/outputs/{filename}",
        "filename": filename,
        "voice": voice,
        "gender": request.gender,
        "speed": request.speed,
        "format": "mp3",
    }
