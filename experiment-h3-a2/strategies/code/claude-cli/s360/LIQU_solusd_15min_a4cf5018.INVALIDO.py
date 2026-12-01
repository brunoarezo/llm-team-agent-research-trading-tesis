import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (10, 60, "int"),
    "rango_mult": (1.2, 3.5, "float"),
    "cierre_pct": (0.1, 0.45, "float"),
    "tick_mult": (1.0, 3.0, "float"),
    "tendencia_bars": (30, 200, "int"),
}


def indicators(df, vol_window, rango_mult, cierre_pct, tick_mult, tendencia_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = high - low
    rango_mediana = rango.rolling(vol_window, min_periods=vol_window).median()
    rango_ratio = rango / rango_mediana.replace(0, np.nan)

    rango_safe = rango.replace(0, np.nan)
    cierre_rel = (close - low) / rango_safe

    vol_mediana = volume.rolling(vol_window, min_periods=vol_window).median()
    vol_ratio = volume / vol_mediana.replace(0, np.nan)

    media_tendencia = close.rolling(tendencia_bars, min_periods=tendencia_bars).mean()

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    punto_medio_barra = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_mediana"] = rango_mediana
    out["rango_ratio"] = rango_ratio
    out["cierre_rel"] = cierre_rel
    out["vol_mediana"] = vol_mediana
    out["vol_ratio"] = vol_ratio
    out["media_tendencia"] = media_tendencia
    out["atr14"] = atr14
    out["punto_medio_barra"] = punto_medio_barra
    out["low_barra"] = low
    out["high_barra"] = high
    return out


def generate_signals(df, vol_window, rango_mult, cierre_pct, tick_mult, tendencia_bars):
    ind = indicators(df, vol_window, rango_mult, cierre_pct, tick_mult, tendencia_bars)
    close = df["close"]

    cond_rango = ind["rango_ratio"] > rango_mult
    cond_cierre_bajo = ind["cierre_rel"] < cierre_pct
    cond_volumen = ind["vol_ratio"] > tick_mult
    cond_tendencia = close > ind["media_tendencia"]

    entries = cond_rango & cond_cierre_bajo & cond_volumen & cond_tendencia
    entries = entries.fillna(False)

    hold_max = 20
    stop_atr = 1.5

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())

    close_vals = close.to_numpy()
    punto_medio_vals = ind["punto_medio_barra"].to_numpy()
    low_vals = ind["low_barra"].to_numpy()
    atr_vals = ind["atr14"].to_numpy()

    for i in entry_idx:
        objetivo = punto_medio_vals[i]
        stop_ref = low_vals[i]
        atr_i = atr_vals[i]
        if np.isnan(atr_i):
            atr_i = 0.0
        stop_nivel = stop_ref - stop_atr * atr_i

        limite = min(n - 1, i + hold_max)
        salida_idx = None
        for j in range(i + 1, limite + 1):
            if close_vals[j] > objetivo or close_vals[j] < stop_nivel:
                salida_idx = j
                break
            if j == limite and salida_idx is None:
                salida_idx = limite

        if salida_idx is not None:
            exits.iloc[salida_idx] = True

    return entries, exits