import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (10, 60, "int"),
    "pctl_rango": (0.05, 0.35, "float"),
    "n_tendencia": (20, 100, "int"),
    "hold_bars": (2, 12, "int"),
    "vol_mult_salida": (1.3, 3.0, "float"),
}


def indicators(df, n_rango, pctl_rango, n_tendencia, hold_bars, vol_mult_salida):
    range_pct = (df["high"] - df["low"]) / df["close"]

    rango_roll = range_pct.rolling(n_rango, min_periods=n_rango)
    rango_percentil = rango_roll.apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )
    rango_media = range_pct.rolling(n_rango, min_periods=n_rango).mean()

    vol_media = df["volume"].rolling(n_rango, min_periods=n_rango).mean()

    sma_tendencia = df["close"].rolling(n_tendencia, min_periods=n_tendencia).mean()

    out = pd.DataFrame(index=df.index)
    out["range_pct"] = range_pct
    out["rango_percentil"] = rango_percentil
    out["rango_media"] = rango_media
    out["vol_media"] = vol_media
    out["sma_tendencia"] = sma_tendencia
    out["volume"] = df["volume"]
    return out


def generate_signals(df, n_rango, pctl_rango, n_tendencia, hold_bars, vol_mult_salida):
    ind = indicators(df, n_rango, pctl_rango, n_tendencia, hold_bars, vol_mult_salida)

    contraccion = ind["rango_percentil"] <= pctl_rango
    actividad_baja = ind["volume"] < ind["vol_media"]
    tendencia_ok = df["close"] > ind["sma_tendencia"]

    entries = (contraccion & actividad_baja & tendencia_ok).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    expansion = ind["range_pct"] > (vol_mult_salida * ind["rango_media"])
    expansion = expansion.fillna(False)

    entry_idx = np.flatnonzero(entries.to_numpy())
    exit_flags = np.zeros(n, dtype=bool)
    expansion_arr = expansion.to_numpy()

    for i in entry_idx:
        limite = min(i + hold_bars, n - 1)
        salida_asignada = None
        for j in range(i + 1, limite + 1):
            if expansion_arr[j]:
                salida_asignada = j
                break
        if salida_asignada is None:
            salida_asignada = limite
        exit_flags[salida_asignada] = True

    exits = pd.Series(exit_flags, index=df.index)

    return entries, exits