import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_inicio": (12, 19, "int"),
    "factor_rango": (1.1, 2.5, "float"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, hora_inicio, factor_rango, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = high - low
    rango_media = rango.rolling(window=20, min_periods=20).mean()
    rango_ratio = rango / rango_media

    rango_denom = rango.replace(0, np.nan)
    posicion_cierre = (close - low) / rango_denom

    volumen_media = volume.rolling(window=20, min_periods=20).mean()
    volumen_ratio = volume / volumen_media

    hora = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_media"] = rango_media
    out["rango_ratio"] = rango_ratio
    out["posicion_cierre"] = posicion_cierre
    out["volumen_media"] = volumen_media
    out["volumen_ratio"] = volumen_ratio
    out["hora"] = hora
    return out


def generate_signals(df, hora_inicio, factor_rango, hold_bars):
    ind = indicators(df, hora_inicio, factor_rango, hold_bars)

    en_ventana = (ind["hora"] >= hora_inicio) & (ind["hora"] < 20)
    rango_expandido = ind["rango_ratio"] > factor_rango
    cierre_fuerte = ind["posicion_cierre"] > (2.0 / 3.0)
    volumen_fuerte = ind["volumen_ratio"] > 1.0

    condiciones_validas = (
        ind["rango_media"].notna()
        & ind["volumen_media"].notna()
        & ind["rango"].notna()
        & (ind["rango"] > 0)
    )

    entries = (
        en_ventana
        & rango_expandido
        & cierre_fuerte
        & volumen_fuerte
        & condiciones_validas
    ).fillna(False)

    low = df["low"]
    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())

    exits = pd.Series(False, index=df.index)
    low_vals = low.to_numpy()

    for idx in entry_idx:
        min_entrada = low_vals[idx]
        limite = min(idx + hold_bars, n - 1)
        salida_idx = limite
        for j in range(idx + 1, limite + 1):
            if low_vals[j] < min_entrada:
                salida_idx = j
                break
        exits.iloc[salida_idx] = True

    return entries, exits