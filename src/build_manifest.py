"""
build_manifest.py — FASE 1

Baca CASME2-coding-20140508.xlsx, saring ke 5-class emotion (buang fear & sadness),
tangani ApexFrame kosong/invalid via titik tengah onset-offset, verifikasi bahwa
file frame onset & apex BENAR-BENAR ADA di disk, lalu tulis manifest_5class.csv.

Jalankan:  python src/build_manifest.py
Output  :  data/manifest_5class.csv
"""
import sys
import pandas as pd

# Impor config baik saat dijalankan sebagai `python src/build_manifest.py`
# maupun sebagai modul. PROJECT_ROOT/src harus ada di path.
sys.path.append(str(__import__("pathlib").Path(__file__).resolve().parent))
import config as C


def parse_frame_int(value):
    """
    ApexFrame kadang bertipe object: bisa '/', '', NaN, atau '59'.
    Kembalikan int kalau valid, else None.
    """
    if pd.isna(value):
        return None
    s = str(value).strip()
    if s in ("", "/", "-", "nan", "None"):
        return None
    try:
        return int(float(s))  # float() dulu menangani '59.0'
    except (ValueError, TypeError):
        return None


def build():
    if not C.CODING_XLSX.exists():
        raise FileNotFoundError(f"Tidak menemukan file coding: {C.CODING_XLSX}")

    df = pd.read_excel(C.CODING_XLSX)
    print(f"[load] {len(df)} baris mentah dari {C.CODING_XLSX.name}")

    # Normalisasi label emosi (lowercase, strip) untuk pencocokan yang aman.
    df["emotion_norm"] = df["Estimated Emotion"].astype(str).str.strip().str.lower()

    # --- Filter 5-class: buang fear & sadness (dan label tak terduga lainnya) ---
    before = len(df)
    df = df[df["emotion_norm"].isin(C.KEEP_EMOTIONS)].copy()
    dropped = before - len(df)
    print(f"[filter] buang {dropped} sampel non-5class (fear/sadness/dll) -> sisa {len(df)}")

    rows, skipped = [], []
    for _, r in df.iterrows():
        subject = int(r["Subject"])
        clip    = str(r["Filename"]).strip()
        emotion = r["emotion_norm"]

        onset  = parse_frame_int(r["OnsetFrame"])
        apex   = parse_frame_int(r["ApexFrame"])
        offset = parse_frame_int(r["OffsetFrame"])

        # Onset wajib ada; tanpa itu sampel tak bisa dipakai.
        if onset is None:
            skipped.append((subject, clip, "onset invalid"))
            continue

        # Tangani apex kosong sesuai keputusan: titik tengah onset-offset.
        apex_source = "xlsx"
        if apex is None:
            if C.APEX_FALLBACK == "midpoint" and offset is not None:
                apex = (onset + offset) // 2
                apex_source = "midpoint"
            else:
                skipped.append((subject, clip, "apex invalid & no fallback"))
                continue

        onset_path = C.frame_path(subject, clip, onset)
        apex_path  = C.frame_path(subject, clip, apex)

        # Verifikasi file benar-benar ada di disk.
        if not onset_path.exists():
            skipped.append((subject, clip, f"onset file hilang: {onset_path.name}"))
            continue
        if not apex_path.exists():
            skipped.append((subject, clip, f"apex file hilang: {apex_path.name}"))
            continue

        rows.append({
            "subject":     subject,
            "clip":        clip,
            "onset_frame": onset,
            "apex_frame":  apex,
            "apex_source": apex_source,
            "onset_path":  str(onset_path),
            "apex_path":   str(apex_path),
            "label_str":   emotion,
            "label_idx":   C.LABEL_TO_IDX[emotion],
        })

    out = pd.DataFrame(rows)
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(C.MANIFEST_CSV, index=False)

    # ------------------------------------------------------------------ report
    print("\n" + "=" * 60)
    print(f"[done] manifest ditulis: {C.MANIFEST_CSV}")
    print(f"[done] total sampel valid: {len(out)}  (dari {len(df)} kandidat 5-class)")
    if skipped:
        print(f"[warn] {len(skipped)} sampel dilewati:")
        for s in skipped:
            print(f"        sub{s[0]:02d} {s[1]}: {s[2]}")

    print("\n[dist] distribusi label (label_str):")
    print(out["label_str"].value_counts().to_string())

    print("\n[dist] sampel per subjek:")
    print(out["subject"].value_counts().sort_index().to_string())

    apex_mid = (out["apex_source"] == "midpoint").sum()
    print(f"\n[apex] {apex_mid} sampel memakai apex titik-tengah (sisanya dari xlsx)")
    print("=" * 60)
    return out


if __name__ == "__main__":
    build()
