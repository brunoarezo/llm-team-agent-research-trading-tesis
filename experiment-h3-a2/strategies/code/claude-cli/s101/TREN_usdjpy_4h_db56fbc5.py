import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (10, 60, "int"),
    "n_tendencia": (20, 120, "int"),
    "n_atr": (5, 30, "int"),
    "k_atr": (1.0, 5.0, "float"),
}


def indicators(df, n_canal, n_tendencia, n_atr, k_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    canal_max_previo = high.rolling(n_canal).max().shift(1)
    media_tendencia = close.rolling(n_tendencia).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_max_previo"] = canal_max_previo
    out["media_tendencia"] = media_tendencia
    out["atr"] = atr
    out["ruptura_alcista"] = close > canal_max_previo
    out["sobre_tendencia"] = close > media_tendencia
    return out


def generate_signals(df, n_canal, n_tendencia, n_atr, k_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    canal_max_previo = high.rolling(n_canal).max().shift(1)
    media_tendencia = close.rolling(n_tendencia).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr).mean()

    entries = (close > canal_max_previo) & (close > media_tendencia)
    entries = entries.fillna(False)

    n = len(df)
    in_pos = False
    max_desde_entrada = np.nan
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    atr_vals = atr.values
    media_vals = media_tendencia.values
    entry_vals = entries.values

    for i in range(n):
        if not in_pos:
            if entry_vals[i]:
                in_pos = True
                max_desde_entrada = close_vals[i]
        else:
            if close_vals[i] > max_desde_entrada:
                max_desde_entrada = close_vals[i]

            atr_i = atr_vals[i]
            media_i = media_vals[i]

            salida_atr = (
                not np.isnan(atr_i)
                and close_vals[i] < (max_desde_entrada - k_atr * atr_i)
            )
            salida_tendencia = (
                not np.isnan(media_i) and close_vals[i] < media_i
            )

            if salida_atr or salida_tendencia:
                exits.iloc[i] = True
                in_pos = False
                max_desde_entrada = np.nan

    return entries, exits