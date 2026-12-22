import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def style_chart(fig, height=400):
    # Samakan tampilan grafik pada semua halaman.
    fig.update_layout(
        height=height, margin=dict(l=12, r=12, t=20, b=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hovermode="x unified", paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.18)")
    return fig


def render(data, model, scaler, lookback, forecast, rupiah, metrics, read_asset_csv, assets):
    st.markdown("""
    <style>
    .block-container {max-width: 1320px; padding-top: 2rem; padding-bottom: 3rem;}
    .telur-hero {background: linear-gradient(115deg,#123c42,#087f76); color: white;
      padding: 30px 34px; border-radius: 20px; margin-bottom: 20px;}
    .telur-hero .eyebrow {font-size: 11px; font-weight: 700; letter-spacing: 2px;
      color: #a8e9d9; margin-bottom: 8px;}
    .telur-hero h1 {font-size: clamp(26px,3.4vw,44px); line-height: 1.15;
      color: white; margin: 0 0 10px; padding: 0;}
    .telur-hero p {color: #dcf5ee; margin: 0; font-size: 15px;}
    div[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.25);
      border-radius: 15px; padding: 16px; background: rgba(128,128,128,.055);}
    div[data-testid="stMetricValue"] {font-weight: 650;}
    div[data-testid="stTabs"] button {font-weight: 600;}
    [data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.2);}
    </style>
    """, unsafe_allow_html=True)

    last = float(data["Harga"].iloc[-1])
    last_date = data["Tanggal"].iloc[-1].strftime("%d-%m-%Y")
    st.markdown(f"""<div class="telur-hero"><div class="eyebrow">DASHBOARD PANGAN · JAWA TENGAH</div>
    <h1>Prediksi Harga Telur Ayam Ras</h1><p>Analisis historis dan proyeksi LSTM · Data terakhir {last_date}</p></div>""",
                unsafe_allow_html=True)

    # Petunjuk dan kontrol tersedia di halaman utama, termasuk pada layar HP.
    with st.expander("Petunjuk penggunaan aplikasi", expanded=False):
        st.markdown("""
        1. Pilih **1 hari**, **3 hari**, **7 hari**, atau **Kustom** pada pengaturan prediksi.
        2. Untuk pilihan Kustom, geser jumlah hari antara 1 dan 30.
        3. Buka tab **Grafik harga** untuk melihat tren dan memilih rentang tanggal.
        4. Buka tab **Tabel prediksi** untuk melihat harga per tanggal dan mengunduh CSV.
        5. Buka tab **Evaluasi model** untuk melihat metrik dan grafik evaluasi.

        Di HP, gulir halaman untuk menemukan pengaturan dan tab. Jika tab terpotong, geser bagian tab ke samping.
        """)

    st.subheader("Pengaturan prediksi")
    choice = st.radio("Jangka waktu", ["1 hari", "3 hari", "7 hari", "Kustom"], index=2, horizontal=True)
    days = st.slider("Jumlah hari", 1, 30, 14) if choice == "Kustom" else int(choice.split()[0])
    future = forecast(data, model, scaler, lookback, days)
    final = float(future["Harga"].iloc[-1])

    a, b, c, d = st.columns(4)
    a.metric("Harga terakhir", rupiah(last))
    b.metric(f"Prediksi hari ke-{days}", rupiah(final))
    c.metric("Perubahan perkiraan", f"{(final / last - 1) * 100:+.2f}%")
    d.metric("Horizon", f"{days} hari")

    overview, detail, evaluation = st.tabs(["Grafik harga", "Tabel prediksi", "Evaluasi model"])
    with overview:
        st.subheader("Tren dan proyeksi harga")
        end = future["Tanggal"].iloc[-1]
        start = max(data["Tanggal"].iloc[0], data["Tanggal"].iloc[-1] - pd.Timedelta(days=90))
        dates = st.date_input("Rentang tanggal grafik", value=(start.date(), end.date()),
                              min_value=data["Tanggal"].iloc[0].date(), max_value=end.date())
        if len(dates) == 2:
            start_date, end_date = dates
            hist = data[data["Tanggal"].dt.date.between(start_date, end_date)]
            fut = future[future["Tanggal"].dt.date.between(start_date, end_date)]
            fig = go.Figure()
            fig.add_scatter(x=hist["Tanggal"], y=hist["Harga"], name="Historis", mode="lines",
                            line=dict(color="#0d9488", width=2.5))
            fig.add_scatter(x=fut["Tanggal"], y=fut["Harga"], name="Prediksi LSTM", mode="lines+markers",
                            line=dict(color="#f59e0b", width=2.5, dash="dash"))
            fig.update_layout(xaxis_title="Tanggal", yaxis_title="Harga (Rp/kg)")
            fig.update_yaxes(tickprefix="Rp ")
            st.plotly_chart(style_chart(fig), use_container_width=True)
        else:
            st.info("Pilih tanggal akhir untuk melengkapi rentang.")
        st.caption("Riwayat harian mencakup harga hasil Forward Fill pada tanggal tanpa catatan.")

    with detail:
        st.subheader(f"Rincian prediksi {days} hari")
        table = future.copy()
        table["Harga (Rp/kg)"] = table["Harga"].map(lambda value: rupiah(value))
        st.dataframe(table[["Tanggal", "Harga (Rp/kg)"]], use_container_width=True, hide_index=True)
        # CSV menyimpan harga numerik agar mudah diolah kembali.
        export = future.copy()
        export["Harga"] = export["Harga"].round(2)
        st.download_button("Unduh hasil CSV", export.to_csv(index=False).encode("utf-8"),
                           file_name=f"prediksi_telur_{days}_hari.csv", mime="text/csv")

    with evaluation:
        st.subheader("Evaluasi satu hari ke depan")
        test = read_asset_csv("prediksi_uji_lstm.csv", parse_dates=["Tanggal"])
        observed = st.checkbox("Hanya harga tercatat dalam XLSX", value=True)
        view = test[test["Teramati"]] if observed else test
        if len(view):
            mae, mse, rmse, mape = metrics(view)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("MAE", rupiah(mae, 2))
            m2.metric("MSE", f"{mse:,.2f}")
            m3.metric("RMSE", rupiah(rmse, 2))
            m4.metric("MAPE", f"{mape:.2f}%")
            fig = go.Figure()
            fig.add_scatter(x=view["Tanggal"], y=view["Aktual"], name="Aktual", mode="lines",
                            line=dict(color="#0d9488"))
            fig.add_scatter(x=view["Tanggal"], y=view["Prediksi"], name="Prediksi", mode="lines",
                            line=dict(color="#f59e0b", dash="dot"))
            st.plotly_chart(style_chart(fig, 350), use_container_width=True)
            st.caption(f"{len(view)} target uji dari hasil Colab.")
        st.divider()
        st.subheader("Evaluasi rekursif 1–30 hari")
        path = assets / "evaluasi_rekursif_1_30_hari.csv"
        if path.exists():
            recursive = pd.read_csv(path)
            fig = go.Figure()
            fig.add_scatter(x=recursive["Hari ke"], y=recursive["MAPE (%)"], mode="lines+markers",
                            name="MAPE", line=dict(color="#0d9488", width=3))
            fig.update_layout(xaxis_title="Hari ke depan", yaxis_title="MAPE (%)")
            st.plotly_chart(style_chart(fig, 320), use_container_width=True)
            with st.expander("Rincian metrik per hari"):
                st.dataframe(recursive, use_container_width=True, hide_index=True)
        else:
            st.info("Berkas evaluasi rekursif belum tersedia.")
