import pandas as pd
import numpy as np

# Estrategia: seguimiento de tendencia en XAUUSD (4h) por persistencia de
# cierres sobre banda superior (media + k*desviación), con confirmación de
# pendiente positiva de la media, y salida por cruce de media rápida o por
# límite de barras en posición.

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),        # periodo de la media/banda de referencia
    "band_k": (1.0, 3.0, "float"),  # ancho de la banda en desviaciones típicas
    "persist_n": (2, 10, "int"),    # barras consecutivas exigidas por encima de la banda
    "ma_rapida": (3, 20, "int"),    # media rápida usada para la salida
    "hold_max": (10, 60, "int"),    # límite máximo de barras en posición
}


def indicators(df, ma_n, band_k, persist_n, ma_rapida, hold_max):
    close = df["close"]

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    std = close.rolling(window=ma_n, min_periods=ma_n).std()
    upper_band = ma + band_k * std

    # Distancia continua del cierre a la banda superior (positiva = por encima)
    dist_to_band = close - upper_band

    # Pendiente de la media medida sobre las últimas persist_n barras
    ma_slope = ma.diff(persist_n)

    # Cuántas de las últimas persist_n barras cerraron por encima de la banda
    above_band = (close > upper_band).astype(float)
    persist_count = above_band.rolling(window=persist_n, min_periods=persist_n).sum()

    # Media rápida usada en la salida
    fast_ma = close.rolling(window=ma_rapida, min_periods=ma_rapida).mean()

    out = pd.DataFrame(
        {
            "ma_n_mean": ma,
            "std_n": std,
            "upper_band": upper_band,
            "dist_to_band": dist_to_band,
            "ma_slope": ma_slope,
            "persist_count": persist_count,
            "fast_ma": fast_ma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, band_k, persist_n, ma_rapida, hold_max):
    ind = indicators(df, ma_n, band_k, persist_n, ma_rapida, hold_max)
    close = df["close"]

    # --- Entrada ---
    # Cierre ha permanecido por encima de la banda superior durante persist_n
    # barras consecutivas (incluida la actual) y la media tiene pendiente
    # positiva medida sobre ese mismo tramo. Todo con datos ya cerrados.
    persisted_above = ind["persist_count"] >= persist_n
    slope_positive = ind["ma_slope"] > 0

    entries = (persisted_above & slope_positive).fillna(False)

    # --- Salida ---
    # Cruce a la baja de la media rápida
    exit_fast_ma = (close < ind["fast_ma"]).fillna(False)

    # Límite de barras en posición: se cuenta desde la última barra de entrada
    entry_int = entries.astype(int)
    group_id = entry_int.cumsum()
    bars_in_group = pd.Series(
        np.arange(len(df)), index=df.index
    ) - pd.Series(np.arange(len(df)), index=df.index).where(entries).ffill().fillna(-1)
    # bars_in_group vale 0 en la propia barra de entrada, 1 en la siguiente, etc.
    hold_exceeded = (group_id > 0) & (bars_in_group >= hold_max)

    exits = (exit_fast_ma | hold_exceeded).fillna(False)

    return entries.astype(bool), exits.astype(bool)