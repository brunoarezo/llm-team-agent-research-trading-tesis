import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "barras_caida": (2, 10, "int"),
    "k_atr": (1.5, 4.0, "float"),
    "atr_ventana": (50, 400, "int"),
    "pct_tics": (0.70, 0.98, "float"),
    "hold_max": (6, 70, "int"),
}


def indicators(df, barras_caida, k_atr, atr_ventana, pct_tics, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=int(atr_ventana), min_periods=int(atr_ventana)).mean()

    ret_caida = close - close.shift(int(barras_caida))
    caida_en_atr = ret_caida / atr.replace(0, np.nan)

    vol_percentil = volume.rolling(
        window=int(atr_ventana), min_periods=int(atr_ventana)
    ).apply(lambda x: (x < x.iloc[-1]).mean(), raw=False)

    media_previa = close.shift(1).rolling(
        window=int(barras_caida), min_periods=int(barras_caida)
    ).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["caida_en_atr"] = caida_en_atr
    out["vol_percentil"] = vol_percentil
    out["media_previa"] = media_previa
    return out


def generate_signals(df, barras_caida, k_atr, atr_ventana, pct_tics, hold_max):
    ind = indicators(df, barras_caida, k_atr, atr_ventana, pct_tics, hold_max)
    close = df["close"]

    cond_caida = ind["caida_en_atr"] < -float(k_atr)
    cond_tics = ind["vol_percentil"] >= float(pct_tics)

    entries = (cond_caida & cond_tics).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())
    media_previa = ind["media_previa"].to_numpy()
    close_vals = close.to_numpy()

    hold_max_int = int(hold_max)
    for i in entry_idx:
        objetivo = media_previa[i]
        limite = min(i + hold_max_int, n - 1)
        exit_pos = limite
        if not np.isnan(objetivo):
            for j in range(i + 1, limite + 1):
                if close_vals[j] >= objetivo:
                    exit_pos = j
                    break
        exits.iloc[exit_pos] = True

    return entries, exits