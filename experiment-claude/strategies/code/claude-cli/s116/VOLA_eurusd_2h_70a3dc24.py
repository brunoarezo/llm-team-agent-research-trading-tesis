import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rv_n": (5, 40, "int"),
    "ma_n": (10, 60, "int"),
    "comp_pct": (5.0, 40.0, "float"),
    "band_k": (0.2, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, rv_n, ma_n, comp_pct, band_k, hold_max):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    rv = log_ret.rolling(rv_n).std()

    # Percentiles de la propia distribución de rv en las últimas 500 barras
    # (solo pasado/presente: rolling window, sin desplazamientos futuros).
    rv_low = rv.rolling(500, min_periods=100).quantile(comp_pct / 100.0)
    rv_high = rv.rolling(500, min_periods=100).quantile(1.0 - comp_pct / 100.0)

    ma = close.rolling(ma_n).mean()
    lower_band = ma - band_k * rv * close

    compression = (rv < rv_low).astype(float)
    expansion = (rv > rv_high).astype(float)

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "rv": rv,
            "rv_low": rv_low,
            "rv_high": rv_high,
            "ma": ma,
            "lower_band": lower_band,
            "compression": compression,
            "expansion": expansion,
        },
        index=df.index,
    )
    return out


def generate_signals(df, rv_n, ma_n, comp_pct, band_k, hold_max):
    ind = indicators(df, rv_n, ma_n, comp_pct, band_k, hold_max)
    close = df["close"]

    compression = ind["compression"] > 0.5
    expansion = ind["expansion"] > 0.5
    ma = ind["ma"]
    lower_band = ind["lower_band"]

    # Entrada: régimen de compresión activo y cierre por debajo de la banda
    # inferior del corredor (esquina que el dealer largo de gamma defiende).
    entries = (compression & (close < lower_band)).fillna(False)

    # Salida 1: el cierre recupera la media móvil (vuelve al centro del rango).
    exit_ma = (close > ma).fillna(False)

    # Salida 2: la compresión ha terminado (rv supera el percentil alto).
    exit_vol = expansion.fillna(False)

    # Salida 3: límite de barras en la operación, calculado de forma vectorizada
    # y solo con información pasada/presente (sin mirar al futuro).
    bar_pos = pd.Series(np.arange(len(df)), index=df.index, dtype=float)
    last_entry_pos = bar_pos.where(entries).ffill()
    bars_held = bar_pos - last_entry_pos
    exit_hold = (bars_held >= hold_max).fillna(False)

    exits = (exit_ma | exit_vol | exit_hold).fillna(False)

    return entries, exits