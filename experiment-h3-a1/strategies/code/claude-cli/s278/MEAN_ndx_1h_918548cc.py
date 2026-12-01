import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_impulso": (5, 30, "int"),
    "k": (1.0, 4.0, "float"),
    "atr_n": (5, 30, "int"),
    "pct_tics": (0.70, 0.98, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_impulso, k, atr_n, pct_tics, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret_n = close / close.shift(n_impulso) - 1

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    umbral_ret = -k * (atr / close)

    tics_percentil = volume.rolling(250, min_periods=50).apply(
        lambda x: (x < x[-1]).mean(), raw=True
    )

    low_prev = low.shift(1)
    agotamiento = low >= low_prev

    ma_impulso = close.rolling(n_impulso, min_periods=n_impulso).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["atr"] = atr
    out["umbral_ret"] = umbral_ret
    out["tics_percentil"] = tics_percentil
    out["agotamiento"] = agotamiento.astype(float)
    out["ma_impulso"] = ma_impulso
    return out


def generate_signals(df, n_impulso, k, atr_n, pct_tics, hold_max):
    ind = indicators(df, n_impulso, k, atr_n, pct_tics, hold_max)
    close = df["close"]

    cond_desplazamiento = ind["ret_n"] < ind["umbral_ret"]
    cond_tics = ind["tics_percentil"] >= pct_tics
    cond_agotamiento = ind["agotamiento"] > 0.5

    entries_raw = cond_desplazamiento & cond_tics & cond_agotamiento
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    close_vals = close.values
    ma_vals = ind["ma_impulso"].values
    entry_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entry_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            ma_val = ma_vals[i]
            salida_por_media = (not np.isnan(ma_val)) and (close_vals[i] > ma_val)
            salida_por_tiempo = bars_in_position >= hold_max
            if salida_por_media or salida_por_tiempo:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0

    return entries, exits