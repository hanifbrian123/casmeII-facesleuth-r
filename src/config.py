"""
config.py — satu sumber kebenaran untuk semua path & konstanta.
Edit HANYA di sini kalau struktur folder berubah; modul lain mengimpor dari sini.
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# PATHS
# ----------------------------------------------------------------------------
# Root proyek = folder tempat file ini berada, naik satu level (src/ -> root).
# Kalau kamu menaruh config.py di src/, ini menunjuk ke D:\DEV\Projects\casmeII-facesleuth-r
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR  = PROJECT_ROOT / "dataset"
CROPPED_DIR  = DATASET_DIR / "Cropped"
CODING_XLSX  = DATASET_DIR / "CASME2-coding-20140508.xlsx"

# Data turunan (dibuat oleh pipeline, bukan data mentah)
DATA_DIR     = PROJECT_ROOT / "data"
MANIFEST_CSV = DATA_DIR / "manifest_5class.csv"
FLOW_DIR     = DATA_DIR / "flow"

# ----------------------------------------------------------------------------
# DATASET / LABEL
# ----------------------------------------------------------------------------
# 5-class emotion protocol: fear & sadness DIBUANG.
KEEP_EMOTIONS = ["happiness", "disgust", "surprise", "repression", "others"]

# Pemetaan label string -> indeks integer (urutan tetap, jangan diubah setelah training).
LABEL_TO_IDX = {name: i for i, name in enumerate(sorted(KEEP_EMOTIONS))}
IDX_TO_LABEL = {i: name for name, i in LABEL_TO_IDX.items()}

# Jumlah sampel yang diharapkan per kelas (untuk sanity-check, dari file rilismu).
# Catatan: angka final bisa sedikit bergeser tergantung penanganan apex; ini panduan.
EXPECTED_COUNTS = {"others": 99, "disgust": 63, "happiness": 32,
                   "repression": 27, "surprise": 25}

# Pola nama file frame: reg_img{N}.jpg  (TANPA zero-padding)
FRAME_PREFIX = "reg_img"
FRAME_EXT    = ".jpg"

# Penanganan apex kosong: "midpoint" = pakai titik tengah onset-offset, "drop" = buang.
APEX_FALLBACK = "midpoint"

NUM_SUBJECTS = 26
NUM_CLASSES  = len(KEEP_EMOTIONS)


def subject_dirname(subject_id: int) -> str:
    """xlsx Subject=1 -> nama folder 'sub01' (zero-padded 2 digit)."""
    return f"sub{int(subject_id):02d}"


def frame_path(subject_id: int, clip: str, frame_num: int) -> Path:
    """Susun path absolut ke satu frame: .../Cropped/sub01/EP02_01f/reg_img46.jpg"""
    return CROPPED_DIR / subject_dirname(subject_id) / clip / f"{FRAME_PREFIX}{int(frame_num)}{FRAME_EXT}"
