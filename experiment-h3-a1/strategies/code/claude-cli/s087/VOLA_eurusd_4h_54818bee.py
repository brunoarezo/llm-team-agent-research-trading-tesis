import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (8, 40, "int"),
    "k_rango": (1.3, 3.0, "float"),
    "n_lookback": (2, 12, "int"),
    "m_atr": (0.3, 2.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_atr, k_rango, n_lookback, m_atr, hold_max):
    rango = df["high"] - df["low"]
    atr = rango.rolling(window=n_atr, min_periods=n_atr).mean()

    pos_en_rango = (df["close"] - df["low"]) / rango.replace(0, np.nan)
    close_pasado = df["close"].shift(n_lookback)

    es_capitulacion = (rango > k_rango * atr) & (pos_en_rango <= 1.0 / 3.0) & (df["close"] < close_pasado)

    media_close = df["close"].rolling(window=n_atr, min_periods=n_atr).mean()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["atr"] = atr
    out["pos_en_rango"] = pos_en_rango
    out["close_pasado"] = close_pasado
    out["es_capitulacion"] = es_capitulacion
    out["media_close"] = media_close
    return out


def generate_signals(df, n_atr, k_rango, n_lookback, m_atr, hold_max):
    ind = indicators(df, n_atr, k_rango, n_lookback, m_atr, hold_max)

    entries = ind["es_capitulacion"].fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = df["close"].to_numpy()
    open_vals = df["open"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    media_vals = ind["media_close"].to_numpy()

    for i in entry_idx:
        atr_i = atr_vals[i]
        if np.isnan(atr_i):
            continue
        objetivo = open_vals[i] + m_atr * atr_i

        limite = min(i + hold_max, n - 1)
        salida_idx = None
        for j in range(i + 1, limite + 1):
            cierre_j = close_vals[j]
            media_j = media_vals[j]
            cruce_media = (not np.isnan(media_j)) and (cierre_j > media_j)
            if cierre_j > objetivo or cruce_media:
                salida_idx = j
                break
        if salida_idx is None:
            salida_idx = limite
        exits.iloc[salida_idx] = True

    return entries, exits