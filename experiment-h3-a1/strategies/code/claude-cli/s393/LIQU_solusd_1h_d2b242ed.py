import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_atr": (0.5, 3.0, "float"),
    "vent_atr": (10, 100, "int"),
    "cuantil_tics": (0.80, 0.98, "float"),
    "vent_tics": (100, 800, "int"),
    "hold_barras": (2, 20, "int"),
}


def indicators(df, k_atr, vent_atr, cuantil_tics, vent_tics, hold_barras):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=int(vent_atr), min_periods=int(vent_atr)).mean()

    ret = (close - open_) / open_
    caida_umbral = -float(k_atr) * atr / close

    vent_tics_int = int(vent_tics)
    vol_quantile = volume.rolling(
        window=vent_tics_int, min_periods=vent_tics_int
    ).quantile(float(cuantil_tics))

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["atr"] = atr
    out["caida_umbral"] = caida_umbral
    out["volume"] = volume
    out["vol_quantile"] = vol_quantile
    out["cae_fuerte"] = ret < caida_umbral
    out["pico_tics"] = volume > vol_quantile
    return out


def generate_signals(df, k_atr, vent_atr, cuantil_tics, vent_tics, hold_barras):
    ind = indicators(df, k_atr, vent_atr, cuantil_tics, vent_tics, hold_barras)

    condicion = (ind["cae_fuerte"] & ind["pico_tics"]).fillna(False)

    entries = condicion.copy()
    exits = pd.Series(False, index=df.index)

    open_ = df["open"]
    close = df["close"]
    n = len(df)
    hold = int(hold_barras)

    entry_idx_list = np.flatnonzero(entries.to_numpy())

    for idx in entry_idx_list:
        open_entrada = open_.iloc[idx]
        limite = min(idx + hold, n - 1)
        salida_idx = limite
        for j in range(idx + 1, limite + 1):
            if close.iloc[j] > open_entrada:
                salida_idx = j
                break
        exits.iloc[salida_idx] = True

    return entries, exits