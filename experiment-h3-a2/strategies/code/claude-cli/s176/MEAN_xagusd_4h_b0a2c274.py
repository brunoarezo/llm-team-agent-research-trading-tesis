import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_caida": (20, 90, "int"),
    "n_act": (10, 60, "int"),
    "caida_min": (0.015, 0.08, "float"),
    "act_max": (0.5, 1.2, "float"),
    "pico_mult": (1.5, 4.0, "float"),
}


def indicators(df, n_caida, n_act, caida_min, act_max, pico_mult):
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    n_caida_i = int(n_caida)
    n_act_i = int(n_act)

    max_high = high.rolling(n_caida_i, min_periods=n_caida_i).max()
    caida = (close / max_high) - 1.0

    vol_media = volume.rolling(n_act_i, min_periods=n_act_i).mean()
    act = volume / vol_media

    vol_max_reciente = volume.rolling(n_act_i, min_periods=n_act_i).max()
    pico_ratio = vol_max_reciente / vol_media

    sma_act = close.rolling(n_act_i, min_periods=n_act_i).mean()

    out = pd.DataFrame(index=df.index)
    out["caida"] = caida
    out["act"] = act
    out["vol_media"] = vol_media
    out["pico_ratio"] = pico_ratio
    out["sma_act"] = sma_act
    return out


def generate_signals(df, n_caida, n_act, caida_min, act_max, pico_mult):
    ind = indicators(df, n_caida, n_act, caida_min, act_max, pico_mult)

    caida = ind["caida"]
    act = ind["act"]
    pico_ratio = ind["pico_ratio"]
    sma_act = ind["sma_act"]
    close = df["close"]

    valid = caida.notna() & act.notna() & pico_ratio.notna() & sma_act.notna()

    condicion_entrada = (
        valid
        & (caida < -caida_min)
        & (act < act_max)
        & (pico_ratio >= pico_mult)
    )

    entries = condicion_entrada.fillna(False)

    hold_max = int(n_act)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    sma_vals = sma_act.to_numpy()

    for i in entry_idx:
        limite = min(i + hold_max, n - 1)
        salida_hecha = False
        for j in range(i + 1, limite + 1):
            if not np.isnan(sma_vals[j]) and close_vals[j] > sma_vals[j]:
                exits.iloc[j] = True
                salida_hecha = True
                break
        if not salida_hecha and limite > i:
            exits.iloc[limite] = True

    return entries, exits