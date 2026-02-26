"""
AutoGluon TimeSeries - sadece AutoGluon odakli, kontrol paneli ile ornek
Dataset: AutoGluon ornek veri seti (M4 hourly, autogluon.s3)
"""

from __future__ import annotations

from pathlib import Path
import ssl
import time
import urllib.request

import pandas as pd

try:
    from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor
except ImportError as exc:
    raise SystemExit(
        "autogluon.timeseries bulunamadi. Kurulum:\n"
        "  pip install autogluon.timeseries\n"
    ) from exc


BASE_DIR = Path(__file__).parent
WORK_DIR = BASE_DIR / "autogluon"
DATA_DIR = WORK_DIR / "data"
RESULTS_DIR = WORK_DIR / "results"
MODELS_DIR = WORK_DIR / "models"

DATASET_URL = "https://autogluon.s3.amazonaws.com/datasets/timeseries/m4_hourly/train.csv"

# ==========================
# AutoGluon kontrol paneli
# ==========================
CONTROL = {
    # Modelin kac adim ileri tahmin edecegi
    "prediction_length": 48,
    # Zaman frekansi (H: saatlik, D: gunluk, W: haftalik, M: aylik)
    "freq": "H",
    # Degerlendirme metrigi (MASE, MAPE, SMAPE, RMSE, WAPE, ...)
    "eval_metric": "MASE",
    # Toplam egitim suresi (saniye)
    "time_limit": 180,
    # Preset kalite/seviye (fast_training, medium_quality, high_quality)
    "presets": "medium_quality",
    # Otomatik dogrulama pencere sayisi
    "num_val_windows": 2,
    # Ensemble aktif mi?
    "enable_ensemble": True,
    # Finalde tum veriyi kullanarak tekrar egitme
    "refit_full": False,
    # Rastgelelik kontrolu
    "random_seed": 42,
    # Tahmin quantile'lari (belirsizlik bandi)
    "quantile_levels": [0.1, 0.5, 0.9],
    # Model kapsami / hiperparametre kontrolu (None -> default)
    # Ornek:
    # "hyperparameters": {"ETS": {}, "Theta": {}, "Naive": {}, "SeasonalNaive": {}},
    "hyperparameters": None,
    # Log seviyesi (0: sessiz, 2: detayli)
    "verbosity": 2,
}

# Demo hizlandirma (ornek icin seriyi / uzunlugu kisalt)
SAMPLING = {
    "max_series": 50,
    "max_points_per_series": 400,
}


def download_file(url: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    ctx = ssl._create_unverified_context()
    with urllib.request.urlopen(url, context=ctx) as response, open(dest, "wb") as f:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    return dest


def load_m4_hourly() -> pd.DataFrame:
    local_path = DATA_DIR / "m4_hourly_train.csv"
    download_file(DATASET_URL, local_path)
    df = pd.read_csv(local_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["item_id", "timestamp"])

    if SAMPLING["max_series"]:
        keep_ids = df["item_id"].drop_duplicates().head(SAMPLING["max_series"])
        df = df[df["item_id"].isin(keep_ids)]
    if SAMPLING["max_points_per_series"]:
        df = df.groupby("item_id", as_index=False).tail(SAMPLING["max_points_per_series"])
    return df


def main() -> None:
    print("=" * 88)
    print("AutoGluon TimeSeries - Kontrol Paneli (sadece AutoGluon)")
    print("=" * 88)

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("\nVeri seti indiriliyor ve hazirlaniyor (M4 hourly)...")
    df = load_m4_hourly()
    print(f"Seri sayisi : {df['item_id'].nunique()}")
    print(f"Toplam satir: {len(df)}")

    ts_df = TimeSeriesDataFrame.from_data_frame(
        df,
        id_column="item_id",
        timestamp_column="timestamp",
    )

    predictor = TimeSeriesPredictor(
        target="target",
        prediction_length=CONTROL["prediction_length"],
        freq=CONTROL["freq"],
        eval_metric=CONTROL["eval_metric"],
        path=str(MODELS_DIR),
        quantile_levels=CONTROL["quantile_levels"],
        verbosity=CONTROL["verbosity"],
    )

    fit_kwargs = {
        "time_limit": CONTROL["time_limit"],
        "presets": CONTROL["presets"],
        "num_val_windows": CONTROL["num_val_windows"],
        "enable_ensemble": CONTROL["enable_ensemble"],
        "refit_full": CONTROL["refit_full"],
        "random_seed": CONTROL["random_seed"],
        "hyperparameters": CONTROL["hyperparameters"],
        "verbosity": CONTROL["verbosity"],
    }

    print("\nEgitim basliyor...")
    start = time.time()
    predictor.fit(ts_df, **fit_kwargs)
    print(f"Egitim bitti. Sure: {time.time() - start:.1f}s")

    print("\nLeaderboard (dahili validasyon):")
    leaderboard = predictor.leaderboard(ts_df, silent=True)
    print(leaderboard.head(10))
    leaderboard.to_csv(RESULTS_DIR / "leaderboard.csv", index=False)

    print("\nTahmin uretiliyor...")
    forecasts = predictor.predict(ts_df)
    forecasts.to_pandas().to_csv(RESULTS_DIR / "forecasts.csv")

    print("\nCiktilar:")
    print(f"- Modeller: {MODELS_DIR}")
    print(f"- Leaderboard: {RESULTS_DIR / 'leaderboard.csv'}")
    print(f"- Tahminler: {RESULTS_DIR / 'forecasts.csv'}")

    print("\nKontrol edebileceklerin (ozet):")
    for key in [
        "prediction_length",
        "freq",
        "eval_metric",
        "time_limit",
        "presets",
        "num_val_windows",
        "enable_ensemble",
        "refit_full",
        "random_seed",
        "quantile_levels",
        "hyperparameters",
    ]:
        print(f"- {key}: {CONTROL[key]}")


if __name__ == "__main__":
    main()
