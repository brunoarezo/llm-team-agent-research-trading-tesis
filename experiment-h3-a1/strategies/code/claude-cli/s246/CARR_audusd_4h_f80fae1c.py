import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_largo": (80, 260, "int"),
    "tics_n": (3, 20, "int"),
    "pct_tics": (10.0, 45.0, "float"),
    "pull_n": (3, 15, "int"),
    "hold_bars": (5, 40, "int"),
}


def indicators(df, sma_largo, tics_n, pct_tics, pull_n, hold_bars):
    close = df["close"]
    volume = df["volume"]

    sma_estructura = close.rolling(sma_largo, min_periods=sma_largo).mean()

    actividad_tics = volume.rolling(tics_n, min_periods=tics_n).mean()

    percentil_tics = actividad_tics.rolling(250, min_periods=50).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    media_pullback = close.rolling(pull_n, min_periods=pull_n).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_estructura"] = sma_estructura
    out["actividad_tics"] = actividad_tics
    out["percentil_tics"] = percentil_tics
    out["media_pullback"] = media_pullback
    out["estructura_alcista"] = close > sma_estructura
    out["actividad_deprimida"] = percentil_tics < pct_tics
    out["retroceso_menor"] = close < media_pullback
    return out


def generate_signals(df, sma_largo, tics_n, pct_tics, pull_n, hold_bars):
    ind = indicators(df, sma_largo, tics_n, pct_tics, pull_n, hold_bars)

    entries = (
        ind["estructura_alcista"]
        & ind["actividad_deprimida"]
        & ind["retroceso_menor"]
    ).fillna(False)

    perdida_estructura = ~ind["estructura_alcista"].fillna(False)

    exits = pd.Series(False, index=df.index)
    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        limite = min(i + hold_bars, n - 1)
        salida_temporal = limite
        salida_estructura = None
        ventana = perdida_estructura.iloc[i + 1: limite + 1]
        rotos = np.flatnonzero(ventana.to_numpy())
        if len(rotos) > 0:
            salida_estructura = i + 1 + rotos[0]

        if salida_estructura is not None:
            idx_salida = salida_estructura
        else:
            idx_salida = salida_temporal

        exits.iloc[idx_salida] = True

    return entries, exits