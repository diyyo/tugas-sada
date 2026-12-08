import io
import os
import tempfile
import numpy as np
import pandas as pd
import xarray as xr
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Konfigurasi halaman utama
st.set_page_config(
    page_title="Dashboard Meteorologi & Prediksi ML (.nc)",
    page_icon="🌦️",
    layout="wide",
)


def _open_netcdf_bytes(file_bytes: bytes) -> xr.Dataset:
    """Membuka byte file .nc dengan fallback otomatis antar backend (h5netcdf -> netcdf4 -> scipy)."""
    errors = []

    # 1. Prioritas utama: baca langsung di memori via h5netcdf (membutuhkan h5py)
    try:
        with xr.open_dataset(io.BytesIO(file_bytes), engine="h5netcdf") as ds_raw:
            return ds_raw.load()
    except Exception as e:
        errors.append(f"h5netcdf: {e}")

    # 2. Fallback: tulis ke file sementara lalu baca via netcdf4 (tidak butuh h5py)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".nc") as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name
        with xr.open_dataset(tmp_path, engine="netcdf4") as ds_raw:
            return ds_raw.load()
    except Exception as e:
        errors.append(f"netcdf4: {e}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    # 3. Fallback terakhir: format NetCDF3 klasik via scipy
    try:
        with xr.open_dataset(io.BytesIO(file_bytes), engine="scipy") as ds_raw:
            return ds_raw.load()
    except Exception as e:
        errors.append(f"scipy: {e}")

    raise RuntimeError("Semua backend NetCDF gagal membaca file -> " + " | ".join(errors))


@st.cache_data(show_spinner="Memuat dan memproses dataset NetCDF...")
def load_and_process_dataset(file_bytes: bytes) -> tuple[xr.Dataset, str, str, str]:
    """Memuat dataset NetCDF dan menghitung variabel turunan (suhu °C, kecepatan & arah angin)."""
    ds = _open_netcdf_bytes(file_bytes)

    # Deteksi nama dimensi waktu dan koordinat secara otomatis (kompatibel dengan format ERA5 lama & baru)
    time_dim = "valid_time" if "valid_time" in ds.dims else "time"
    lat_dim = "latitude" if "latitude" in ds.dims else "lat"
    lon_dim = "longitude" if "longitude" in ds.dims else "lon"

    # Konversi suhu 2m (t2m) dari Kelvin ke Celsius jika satuan masih Kelvin
    if "t2m" in ds.data_vars:
        if float(ds["t2m"].mean()) > 150.0:
            ds["t2m_c"] = ds["t2m"] - 273.15
        else:
            ds["t2m_c"] = ds["t2m"]
        ds["t2m_c"].attrs["units"] = "°C"
        ds["t2m_c"].attrs["long_name"] = "Suhu Permukaan 2m (°C)"

    # Hitung kecepatan dan arah angin dari komponen u10 dan v10
    if "u10" in ds.data_vars and "v10" in ds.data_vars:
        ds["wind_speed"] = np.sqrt(ds["u10"] ** 2 + ds["v10"] ** 2)
        ds["wind_speed"].attrs["units"] = "m/s"
        ds["wind_speed"].attrs["long_name"] = "Kecepatan Angin 10m (m/s)"

        # Arah datang angin (meteorological convention, 0° = Utara)
        ds["wind_dir"] = (np.degrees(np.arctan2(-ds["u10"], -ds["v10"])) + 360) % 360
        ds["wind_dir"].attrs["units"] = "derajat"

    return ds, time_dim, lat_dim, lon_dim


@st.cache_data(show_spinner="Melatih model Machine Learning...")
def train_and_predict_ml(
    df_point: pd.DataFrame,
    target_col: str,
    n_lags: int = 3,
    forecast_steps: int = 12,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Melatih Random Forest Regressor berbasis fitur waktu & lag untuk prediksi deret waktu."""
    df = df_point.copy().sort_values("timestamp").reset_index(drop=True)

    # Rekayasa fitur siklikal waktu
    df["hour"] = df["timestamp"].dt.hour
    df["dayofyear"] = df["timestamp"].dt.dayofyear
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["doy_sin"] = np.sin(2 * np.pi * df["dayofyear"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["dayofyear"] / 365.25)

    # Fitur autoregressive (lag)
    feature_cols = ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]
    for lag in range(1, n_lags + 1):
        col_name = f"lag_{lag}"
        df[col_name] = df[target_col].shift(lag)
        feature_cols.append(col_name)

    df_model = df.dropna().reset_index(drop=True)

    # Pembagian data latih (80%) dan uji (20%) secara kronologis
    split_idx = int(len(df_model) * 0.8)
    train_df = df_model.iloc[:split_idx]
    test_df = df_model.iloc[split_idx:].copy()

    X_train, y_train = train_df[feature_cols], train_df[target_col]
    X_test, y_test = test_df[feature_cols], test_df[target_col]

    model = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    test_df["predicted"] = model.predict(X_test)

    metrics = {
        "r2": r2_score(y_test, test_df["predicted"]),
        "rmse": float(np.sqrt(mean_squared_error(y_test, test_df["predicted"]))),
        "mae": float(mean_absolute_error(y_test, test_df["predicted"])),
    }

    # Prediksi rekursif ke depan (future forecast)
    time_delta = (
        df["timestamp"].iloc[1] - df["timestamp"].iloc[0]
        if len(df) > 1
        else pd.Timedelta(hours=1)
    )
    last_timestamp = df["timestamp"].iloc[-1]
    recent_values = list(df[target_col].iloc[-n_lags:].values)

    future_rows = []
    for step in range(1, forecast_steps + 1):
        next_time = last_timestamp + step * time_delta
        h = next_time.hour
        doy = next_time.dayofyear
        row_features = {
            "hour_sin": np.sin(2 * np.pi * h / 24.0),
            "hour_cos": np.cos(2 * np.pi * h / 24.0),
            "doy_sin": np.sin(2 * np.pi * doy / 365.25),
            "doy_cos": np.cos(2 * np.pi * doy / 365.25),
        }
        for lag in range(1, n_lags + 1):
            row_features[f"lag_{lag}"] = recent_values[-lag]

        X_next = pd.DataFrame([row_features])[feature_cols]
        pred_val = float(model.predict(X_next)[0])
        recent_values.append(pred_val)
        future_rows.append({"timestamp": next_time, "forecast": pred_val})

    df_future = pd.DataFrame(future_rows)
    return test_df, df_future, metrics


# ========================
# SIDEBAR & UPLOAD FILE
# ========================
st.sidebar.title("Pengaturan Dashboard")
uploaded_file = st.sidebar.file_uploader(
    "Unggah Dataset NetCDF (.nc)",
    type=["nc"],
    help="Mendukung format NetCDF4/HDF5 (contoh: data ERA5 dengan variabel t2m, u10, v10).",
)

st.title("Dashboard Analisis Spasial-Temporal Suhu & Angin")
st.caption(
    "Visualisasi interaktif peta spasial, deret waktu titik tunggal, dan prediksi Machine Learning berbasis data NetCDF."
)

if uploaded_file is None:
    st.info("Silakan unggah file `.nc` melalui panel sidebar di sebelah kiri untuk memulai analisis.")
    st.stop()

try:
    ds, time_dim, lat_dim, lon_dim = load_and_process_dataset(uploaded_file.getvalue())
except Exception as e:
    st.error(f"Gagal membaca file NetCDF: {e}")
    st.stop()

# Validasi ketersediaan variabel wajib
required_vars = {"t2m_c", "wind_speed"}
if not required_vars.issubset(set(ds.data_vars)):
    st.error(
        f"Variabel tidak lengkap. Ditemukan: {list(ds.data_vars)}. "
        "Pastikan file memiliki variabel suhu (`t2m`) dan angin (`u10`, `v10`)."
    )
    st.stop()

# Ekstraksi daftar koordinat dan waktu
times = pd.to_datetime(ds[time_dim].values)
lats = np.sort(ds[lat_dim].values)
lons = np.sort(ds[lon_dim].values)

# Kontrol waktu di sidebar
st.sidebar.subheader("Kontrol Peta Spasial")
selected_time_idx = st.sidebar.slider(
    "Pilih Indeks Waktu",
    min_value=0,
    max_value=len(times) - 1,
    value=0,
    format="%d",
)
selected_time = times[selected_time_idx]
st.sidebar.markdown(f"**Waktu Aktif:** `{selected_time.strftime('%Y-%m-%d %H:%M UTC')}`")

# Kontrol titik koordinat di sidebar
st.sidebar.subheader("Kontrol Titik Tunggal (Time Series)")
selected_lat = st.sidebar.select_slider(
    "Latitude (°)",
    options=np.round(lats, 4),
    value=np.round(lats[len(lats) // 2], 4),
)
selected_lon = st.sidebar.select_slider(
    "Longitude (°)",
    options=np.round(lons, 4),
    value=np.round(lons[len(lons) // 2], 4),
)

# ========================
# RINGKASAN METRIK DATASET
# ========================
ds_slice = ds.isel({time_dim: selected_time_idx})
col1, col2, col3, col4 = st.columns(4)
col1.metric("Suhu Rata-rata Spasial", f"{float(ds_slice['t2m_c'].mean()):.2f} °C")
col2.metric("Suhu Maksimum Spasial", f"{float(ds_slice['t2m_c'].max()):.2f} °C")
col3.metric("Angin Rata-rata Spasial", f"{float(ds_slice['wind_speed'].mean()):.2f} m/s")
col4.metric("Angin Maksimum Spasial", f"{float(ds_slice['wind_speed'].max()):.2f} m/s")

# ========================
# TABS UTAMA DASHBOARD
# ========================
tab1, tab2, tab3 = st.tabs(
    ["Peta Suhu & Angin", "Time Series Titik Tunggal", "Prediksi Machine Learning"]
)

# ------------------------
# TAB 1: PETA SPASIAL
# ------------------------
with tab1:
    st.subheader(f"Distribusi Spasial pada {selected_time.strftime('%Y-%m-%d %H:%M UTC')}")
    map_col1, map_col2 = st.columns(2)

    # Peta Suhu
    with map_col1:
        temp_grid = ds_slice["t2m_c"].sortby([lat_dim, lon_dim])
        fig_temp = px.imshow(
            temp_grid.values,
            x=temp_grid[lon_dim].values,
            y=temp_grid[lat_dim].values,
            origin="lower",
            aspect="auto",
            color_continuous_scale="RdYlBu_r",
            labels={"x": "Longitude (°)", "y": "Latitude (°)", "color": "Suhu (°C)"},
            title="Peta Suhu Permukaan 2m (°C)",
        )
        fig_temp.add_trace(
            go.Scatter(
                x=[selected_lon],
                y=[selected_lat],
                mode="markers+text",
                marker=dict(size=12, color="black", symbol="x"),
                text=["Titik Pantau"],
                textposition="top center",
                name="Titik Pantau",
            )
        )
        fig_temp.update_layout(height=460, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_temp, use_container_width=True)

    # Peta Kecepatan & Arah Angin
    with map_col2:
        wind_grid = ds_slice["wind_speed"].sortby([lat_dim, lon_dim])
        dir_grid = ds_slice["wind_dir"].sortby([lat_dim, lon_dim])

        fig_wind = px.imshow(
            wind_grid.values,
            x=wind_grid[lon_dim].values,
            y=wind_grid[lat_dim].values,
            origin="lower",
            aspect="auto",
            color_continuous_scale="Viridis",
            labels={"x": "Longitude (°)", "y": "Latitude (°)", "color": "Kecepatan (m/s)"},
            title="Peta Kecepatan & Arah Angin 10m (m/s)",
        )

        # Subsampling grid vektor agar panah arah angin tetap bersih dan terbaca
        step_lat = max(1, len(wind_grid[lat_dim]) // 12)
        step_lon = max(1, len(wind_grid[lon_dim]) // 12)
        sub_lats = wind_grid[lat_dim].values[::step_lat]
        sub_lons = wind_grid[lon_dim].values[::step_lon]
        sub_dirs = dir_grid.values[::step_lat, ::step_lon]

        lon_mesh, lat_mesh = np.meshgrid(sub_lons, sub_lats)
        # Konversi arah datang angin ke arah hembus untuk sudut ikon panah Plotly
        flow_angles = (sub_dirs.flatten() + 180) % 360

        fig_wind.add_trace(
            go.Scatter(
                x=lon_mesh.flatten(),
                y=lat_mesh.flatten(),
                mode="markers",
                marker=dict(
                    symbol="arrow",
                    size=10,
                    color="white",
                    angle=flow_angles,
                    line=dict(width=0.8, color="black"),
                ),
                name="Arah Angin",
                hoverinfo="skip",
            )
        )
        fig_wind.update_layout(height=460, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_wind, use_container_width=True)

# ------------------------
# TAB 2: SINGLE-POINT TIME SERIES
# ------------------------
with tab2:
    point_ds = ds.sel({lat_dim: selected_lat, lon_dim: selected_lon}, method="nearest")
    actual_lat = float(point_ds[lat_dim].values)
    actual_lon = float(point_ds[lon_dim].values)

    st.subheader(f"Deret Waktu pada Grid Terdekat ({actual_lat:.3f}°, {actual_lon:.3f}°)")

    df_point = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(point_ds[time_dim].values),
            "Suhu (°C)": point_ds["t2m_c"].values,
            "Kecepatan Angin (m/s)": point_ds["wind_speed"].values,
            "Arah Angin (°)": point_ds["wind_dir"].values,
        }
    ).sort_values("timestamp")

    fig_ts = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=("Variasi Suhu Permukaan 2m (°C)", "Variasi Kecepatan Angin 10m (m/s)"),
    )

    fig_ts.add_trace(
        go.Scatter(
            x=df_point["timestamp"],
            y=df_point["Suhu (°C)"],
            mode="lines+markers",
            name="Suhu (°C)",
            line=dict(color="#D40000", width=2),
            marker=dict(size=4),
        ),
        row=1,
        col=1,
    )

    fig_ts.add_trace(
        go.Scatter(
            x=df_point["timestamp"],
            y=df_point["Kecepatan Angin (m/s)"],
            mode="lines+markers",
            name="Kecepatan Angin (m/s)",
            line=dict(color="#1f77b4", width=2),
            marker=dict(size=4),
        ),
        row=2,
        col=1,
    )

    fig_ts.update_layout(height=540, hovermode="x unified", margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_ts, use_container_width=True)

    with st.expander("Lihat Data Tabel & Unduh CSV Titik Tunggal"):
        st.dataframe(df_point, use_container_width=True)
        st.download_button(
            label="Unduh Time Series (.csv)",
            data=df_point.to_csv(index=False).encode("utf-8"),
            file_name=f"timeseries_{actual_lat:.2f}_{actual_lon:.2f}.csv",
            mime="text/csv",
        )

# ------------------------
# TAB 3: MACHINE LEARNING PREDICTION
# ------------------------
with tab3:
    st.subheader("Prediksi & Forecasting dengan Random Forest Regressor")

    if len(df_point) < 15:
        st.warning("Jumlah langkah waktu terlalu sedikit untuk melatih model ML (minimal 15 langkah waktu).")
    else:
        ml_col1, ml_col2, ml_col3 = st.columns(3)
        with ml_col1:
            target_var = st.selectbox(
                "Variabel Target Prediksi",
                options=["Suhu (°C)", "Kecepatan Angin (m/s)"],
            )
        with ml_col2:
            n_lags = st.slider("Jumlah Lag Historis (Fitur)", min_value=1, max_value=12, value=3)
        with ml_col3:
            forecast_steps = st.slider(
                "Langkah Prediksi ke Depan", min_value=3, max_value=48, value=12
            )

        test_df, df_future, metrics = train_and_predict_ml(
            df_point, target_col=target_var, n_lags=n_lags, forecast_steps=forecast_steps
        )

        # Metrik Evaluasi Model
        m1, m2, m3 = st.columns(3)
        m1.metric("R² Score (Data Uji)", f"{metrics['r2']:.4f}")
        m2.metric("RMSE (Root Mean Squared Error)", f"{metrics['rmse']:.4f}")
        m3.metric("MAE (Mean Absolute Error)", f"{metrics['mae']:.4f}")

        # Plot Aktual vs Prediksi Uji + Forecast Masa Depan
        fig_ml = go.Figure()
        fig_ml.add_trace(
            go.Scatter(
                x=df_point["timestamp"],
                y=df_point[target_var],
                mode="lines",
                name="Data Aktual",
                line=dict(color="#333333", width=2),
            )
        )
        fig_ml.add_trace(
            go.Scatter(
                x=test_df["timestamp"],
                y=test_df["predicted"],
                mode="lines+markers",
                name="Prediksi Data Uji (20%)",
                line=dict(color="#008000", width=2, dash="dash"),
                marker=dict(size=5),
            )
        )
        fig_ml.add_trace(
            go.Scatter(
                x=df_future["timestamp"],
                y=df_future["forecast"],
                mode="lines+markers",
                name=f"Forecast ({forecast_steps} langkah ke depan)",
                line=dict(color="#D40000", width=2.5),
                marker=dict(size=6),
            )
        )

        fig_ml.update_layout(
            title=f"Evaluasi Model & Forecast {target_var}",
            xaxis_title="Waktu",
            yaxis_title=target_var,
            height=460,
            hovermode="x unified",
        )
        st.plotly_chart(fig_ml, use_container_width=True)