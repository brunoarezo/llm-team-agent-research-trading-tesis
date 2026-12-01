import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w": (0.35, 0.75, "float"),
    "cierre_alto": (0.45, 0.80, "float"),
    "e": (1.05, 1.80, "float"),
    "n_rango": (10, 60, "int"),
    "hold_bars": (3, 24, "int"),
}


def indicators(df, w, cierre_alto, e, n_rango, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    rango = high - low
    rango_safe = rango.replace(0, np.nan)

    mecha_inf = np.minimum(open_, close) - low
    cuerpo_sup = close - low

    mecha_inf_rel = mecha_inf / rango_safe
    cierre_rel = cuerpo_sup / rango_safe

    media_rango = rango.rolling(n_rango, min_periods=n_rango).mean()
    media_volume = volume.rolling(n_rango, min_periods=n_rango).mean()

    rango_expandido = rango / media_rango.replace(0, np.nan)
    volumen_relativo = volume / media_volume.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["mecha_inf"] = mecha_inf
    out["mecha_inf_rel"] = mecha_inf_rel
    out["cierre_rel"] = cierre_rel
    out["media_rango"] = media_rango
    out["media_volume"] = media_volume
    out["rango_expandido"] = rango_expandido
    out["volumen_relativo"] = volumen_relativo

    return out


def generate_signals(df, w, cierre_alto, e, n_rango, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, w, cierre_alto, e, n_rango, hold_bars)

    condicion_mecha = ind["mecha_inf_rel"] > w
    condicion_cierre = ind["cierre_rel"] > cierre_alto
    condicion_rango = ind["rango_expandido"] > e
    condicion_volumen = ind["volumen_relativo"] > 1.0

    entries = (
        condicion_mecha
        & condicion_cierre
        & condicion_rango
        & condicion_volumen
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    high_vals = high.to_numpy()
    low_vals = low.to_numpy()
    close_vals = close.to_numpy()

    for i in entry_idx:
        signal_high = high_vals[i]
        signal_low = low_vals[i]
        limite = min(i + hold_bars, n - 1)

        exit_pos = None
        for j in range(i + 1, limite + 1):
            if close_vals[j] > signal_high or close_vals[j] < signal_low:
                exit_pos = j
                break

        if exit_pos is None:
            exit_pos = limite

        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits