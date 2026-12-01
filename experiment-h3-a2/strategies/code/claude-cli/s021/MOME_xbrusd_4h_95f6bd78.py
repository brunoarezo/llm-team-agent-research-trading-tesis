import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (40, 200, "int"),
    "n_corto": (5, 40, "int"),
    "pct_min": (0.0, 0.3, "float"),
    "pct_max": (0.2, 0.6, "float"),
}


def indicators(df, n_largo, n_corto, pct_min, pct_max):
    close = df["close"]
    high = df["high"]

    media_larga = close.rolling(n_largo, min_periods=n_largo).mean()
    max_corto = high.rolling(n_corto, min_periods=n_corto).max()
    max_corto_prev = high.shift(1).rolling(n_corto, min_periods=n_corto).max()

    rango = max_corto - media_larga
    retroceso_pct = (max_corto - close) / rango.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "media_larga": media_larga,
            "max_corto": max_corto,
            "max_corto_prev": max_corto_prev,
            "rango": rango,
            "retroceso_pct": retroceso_pct,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_largo, n_corto, pct_min, pct_max):
    close = df["close"]
    ind = indicators(df, n_largo, n_corto, pct_min, pct_max)

    media_larga = ind["media_larga"]
    max_corto_prev = ind["max_corto_prev"]
    rango = ind["rango"]
    retroceso_pct = ind["retroceso_pct"]

    tendencia_alcista = close > media_larga
    estructura_valida = rango > 0
    retroceso_somero = (retroceso_pct >= pct_min) & (retroceso_pct <= pct_max)
    repunte = close > close.shift(1)

    entries = tendencia_alcista & estructura_valida & retroceso_somero & repunte
    entries = entries.fillna(False)

    exit_impulso = close > max_corto_prev
    exit_invalidacion = close < media_larga
    exits = (exit_impulso | exit_invalidacion).fillna(False)

    return entries, exits