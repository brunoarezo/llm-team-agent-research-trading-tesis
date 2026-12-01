import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (20, 80, "int"),
    "m_media": (30, 150, "int"),
    "k_atr": (1.5, 5.0, "float"),
}


def indicators(df, n_canal, m_media, k_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    n_canal = int(n_canal)
    m_media = int(m_media)
    half_n = max(1, n_canal // 2)
    half_m = max(1, m_media // 2)

    canal_max = high.rolling(n_canal).max().shift(1)
    canal_min_salida = low.rolling(half_n).min().shift(1)

    sma_m = close.rolling(m_media).mean()
    sma_m_prev = sma_m.shift(half_m)
    sma_pendiente_pos = sma_m > sma_m_prev

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_max"] = canal_max
    out["canal_min_salida"] = canal_min_salida
    out["sma_m"] = sma_m
    out["sma_m_prev"] = sma_m_prev
    out["sma_pendiente_pos"] = sma_pendiente_pos
    out["atr14"] = atr14
    out["k_atr"] = k_atr
    return out


def generate_signals(df, n_canal, m_media, k_atr):
    close = df["close"]
    ind = indicators(df, n_canal, m_media, k_atr)

    canal_max = ind["canal_max"]
    canal_min_salida = ind["canal_min_salida"]
    sma_m = ind["sma_m"]
    sma_pendiente_pos = ind["sma_pendiente_pos"]
    atr14 = ind["atr14"]

    entries = (close > canal_max) & (close > sma_m) & sma_pendiente_pos
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    close_vals = close.values
    canal_min_vals = canal_min_salida.values
    sma_vals = sma_m.values
    atr_vals = atr14.values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
        else:
            stop_atr_ok = not np.isnan(entry_atr)
            cond_canal = (not np.isnan(canal_min_vals[i])) and (close_vals[i] < canal_min_vals[i])
            cond_atr = stop_atr_ok and (close_vals[i] < entry_price - k_atr * entry_atr)
            cond_sma = (not np.isnan(sma_vals[i])) and (close_vals[i] < sma_vals[i])

            if cond_canal or cond_atr or cond_sma:
                exits_vals[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits