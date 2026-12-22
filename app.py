from pathlib import Path
import json
import os

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from tensorflow.keras.models import load_model

st.set_page_config(page_title="Prediksi Harga Telur Jawa Tengah", page_icon="🥚", layout="wide")
ROOT = Path(__file__).resolve().parent
ASSETS = Path(os.environ.get("TELUR_ASSET_DIR", str(ROOT / "assets")))


def read_asset_csv(name, **kwargs):
    # Baca CSV dari folder aset aplikasi.
    return pd.read_csv(ASSETS / name, **kwargs)


def rupiah(value, decimals=0):
    return "Rp " + f"{value:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")


@st.cache_resource
def load_assets():
    # Muat model dan scaler dari pelatihan yang sama.
    config = json.loads((ASSETS / "config_lstm.json").read_text(encoding="utf-8"))
    model = load_model(ASSETS / "model_lstm_telur.keras", compile=False)
    scaler = joblib.load(ASSETS / "scaler_telur.pkl")
    return config, model, scaler


@st.cache_data
def load_data():
    # Penanda membedakan harga tercatat dan harga hasil pengisian.
    data = read_asset_csv("data_telur_jateng_clean.csv", parse_dates=["Tanggal"])
    flags = read_asset_csv("penanda_pengamatan.csv", parse_dates=["Tanggal"])
    data = data.merge(flags, on="Tanggal", validate="one_to_one").sort_values("Tanggal").reset_index(drop=True)
    return data


def forecast(data, model, scaler, lookback, days):
    # Masukkan prediksi terbaru ke jendela untuk hari berikutnya.
    values = scaler.transform(data[["Harga"]].tail(lookback).to_numpy())
    window = values.reshape(1, lookback, 1).astype("float32")
    predictions = []
    for _ in range(days):
        pred = model.predict(window, verbose=0).reshape(1, 1)
        predictions.append(float(scaler.inverse_transform(pred)[0, 0]))
        window = np.concatenate((window[:, 1:, :], pred.reshape(1, 1, 1)), axis=1).astype("float32")
    dates = pd.date_range(data["Tanggal"].iloc[-1] + pd.Timedelta(days=1), periods=days)
    return pd.DataFrame({"Tanggal": dates, "Harga": predictions})


def metrics(frame):
    # Hitung dari prediksi uji yang disimpan di Colab.
    actual = frame["Aktual"].to_numpy(dtype=float)
    pred = frame["Prediksi"].to_numpy(dtype=float)
    mse = np.mean((actual - pred) ** 2)
    return np.mean(np.abs(actual - pred)), mse, np.sqrt(mse), np.mean(np.abs((actual - pred) / actual)) * 100


from dashboard_ui import render

try:
    config, model, scaler = load_assets()
    data = load_data()
    lookback = int(config["window_size"])
    if len(data) < lookback or model.input_shape[1:] != (lookback, 1):
        raise ValueError("Panjang data atau bentuk input model tidak sesuai konfigurasi.")
except Exception as exc:
    st.error(f"Berkas model atau data belum dapat dimuat. {exc}")
    st.stop()

render(data, model, scaler, lookback, forecast, rupiah, metrics, read_asset_csv, ASSETS)
