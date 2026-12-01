import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 60, "int"),
    "k_caida": (1.0, 4.0, "float"),
    "mult_vol": (1.2, 4.0, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, lookback, k_caida, mult_vol, hold_bars):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()

    ret_std = ret.rolling(lookback).std()
    vol_median = volume.rolling(lookback).median()

    ret_prev = ret.shift(1)
    ret_std_prev = ret_std.shift(1)
    vol_prev = volume.shift(1)
    vol_median_prev = vol_median.shift(1)

    caida_threshold = -k_caida * ret_std_prev
    caida_detectada = ret_prev < caida_threshold
    volumen_anomalo = vol_prev > (mult_vol * vol_median_prev)

    open_t = df["open"]
    low_t = df["low"]
    low_prev = df["low"].shift(1)

    reposicion_confirmada = (close > open_t) & (low_t >= low_prev)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_prev"] = ret_prev
    out["ret_std_prev"] = ret_std_prev
    out["caida_threshold"] = caida_threshold
    out["vol_prev"] = vol_prev
    out["vol_median_prev"] = vol_median_prev
    out["caida_detectada"] = caida_detectada.astype(float)
    out["volumen_anomalo"] = volumen_anomalo.astype(float)
    out["reposicion_confirmada"] = reposicion_confirmada.astype(float)

    return out


def generate_signals(df, lookback, k_caida, mult_vol, hold_bars):
    ind = indicators(df, lookback, k_caida, mult_vol, hold_bars)

    setup_valido = (
        (ind["caida_detectada"] > 0)
        & (ind["volumen_anomalo"] > 0)
        & (ind["reposicion_confirmada"] > 0)
    )

    entries = setup_valido.fillna(False)

    close = df["close"]
    close_t_menos_2 = close.shift(2)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())

    for idx in entry_idx:
        nivel_recuperacion = close_t_menos_2.iloc[idx]
        limite = min(idx + hold_bars, n - 1)

        salida_idx = limite
        for j in range(idx + 1, limite + 1):
            if not np.isnan(nivel_recuperacion) and close.iloc[j] >= nivel_recuperacion:
                salida_idx = j
                break

        exits.iloc[salida_idx] = True

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits