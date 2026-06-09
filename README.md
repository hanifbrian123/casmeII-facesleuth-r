```bash
casmeII-facesleuth-r/
├── dataset/                      # data mentah (read-only, jangan diubah)
│   ├── Cropped/
│   │   ├── sub01/ ... sub26/
│   ├── CASME2-coding-20140508.xlsx
│   └── CASME2-ObjectiveClasses.xlsx
│
├── data/                         # data turunan hasil preprocessing
│   ├── manifest_5class.csv       # output Fase 1: peta sampel → label + path
│   └── flow/                     # output Fase 2: optical flow tersimpan
│       └── sub01/EP02_01f.npy ...
│
├── src/
│   ├── __init__.py
│   ├── config.py                 # semua hyperparameter & path di satu tempat
│   ├── build_manifest.py         # Fase 1
│   ├── preprocess.py             # Fase 2 (hitung & simpan optical flow)
│   ├── dataset.py                # Fase 3 (PyTorch Dataset + split LOSO)
│   ├── models/
│   │   ├── __init__.py
│   │   ├── soa.py                # modul SOA (jantung paper)
│   │   ├── motion_stream.py      # ResNet-18 + SOA bertumpuk
│   │   ├── appearance_stream.py  # FPF (Swin)
│   │   └── facesleuth_r.py       # fusion + classifier (model utuh)
│   ├── metrics.py                # UF1, UAR, ACC
│   ├── train.py                  # Fase 5 (loop training + LOSO)
│   └── evaluate.py               # Fase 6 (agregasi 26 fold, confusion matrix)
│
├── experiments/                  # output tiap run (jangan di-commit)
│   └── run_2026-06-25_baseline/
│       ├── config_snapshot.yaml
│       ├── fold_metrics.csv
│       ├── confusion_matrix.png
│       └── checkpoints/
│
├── notebooks/                    # eksplorasi & sanity check (opsional)
│   └── 01_inspect_data.ipynb
│
├── requirements.txt
├── .gitignore                    # abaikan data/, experiments/, dataset/
└── README.md
```


## Starting setup guide
- Put the casme II dataset (crop) into the dataset folder:
```bash
dataset/
    crop/
        sub01/
        sub02/
        sub03/
        sub04/
        ...
```