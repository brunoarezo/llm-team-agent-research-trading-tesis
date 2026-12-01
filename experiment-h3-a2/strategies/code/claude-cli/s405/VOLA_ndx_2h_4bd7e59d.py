import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vent_rango": (10, 30, "int"),
    "pct_compresion": (20, 40, "float"),
    "vent_hist": (150, 400, "int"),
    "hold_bars": (5, 12, "int"),
}


def indicators(df, vent_rango, pct_compresion, vent_hist, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = high.rolling(vent_rango).max() - low.rolling(vent_rango).min()

    umbral_compresion = rango.rolling(vent_hist, min_periods=vent_hist).quantile(
        pct_compresion / 100.0
    )

    comprimido = rango <= umbral_compresion

    max_prev = high.shift(1).rolling(vent_rango).max()
    vol_medio_prev = volume.shift(1).rolling(vent_rango).mean()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["umbral_compresion"] = umbral_compresion
    out["comprimido"] = comprimido.astype(float)
    out["max_prev"] = max_prev
    out["vol_medio_prev"] = vol_medio_prev
    out["ruptura"] = (close > max_prev).astype(float)
    out["confirmacion_volumen"] = (volume > vol_medio_prev).astype(float)
    return out


def generate_signals(df, vent_rango, pct_compresion, vent_hist, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    rango = high.rolling(vent_rango).max() - low.rolling(vent_rango).min()
    umbral_compresion = rango.rolling(vent_hist, min_periods=vent_hist).quantile(
        pct_compresion / 100.0
    )
    comprimido = rango <= umbral_compresion

    max_prev = high.shift(1).rolling(vent_rango).max()
    vol_medio_prev = volume.shift(1).rolling(vent_rango).mean()

    ruptura = close > max_prev
    confirmacion_volumen = volume > vol_medio_prev

    entries = (comprimido & ruptura & confirmacion_volumen).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    max_prev_arr = max_prev.to_numpy()
    close_arr = close.to_numpy()

    for i in entry_idx:
        nivel_roto = max_prev_arr[i]
        limite_tiempo = min(i + hold_bars, n - 1)
        salida_hecha = False
        # buscar ruptura fallida entre i+1 y limite_tiempo (inclusive)
        for j in range(i + 1, limite_tiempo + 1):
            if not np.isnan(nivel_roto) and close_arr[j] < nivel_roto:
                exits.iloc[j] = True
                salida_hecha = True
                break
        if not salida_hecha:
            exits.iloc[limite_tiempo] = True

    return entries, exits