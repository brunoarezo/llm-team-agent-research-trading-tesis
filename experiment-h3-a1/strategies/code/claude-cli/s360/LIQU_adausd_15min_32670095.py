import pandas as pd
import numpy as np

PARAM_SPACE = {
    "caida_pct": (0.5, 4.0, "float"),
    "vol_mult": (1.3, 4.0, "float"),
    "vol_ventana": (10, 60, "int"),
    "tercio": (0.2, 0.5, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, caida_pct, vol_mult, vol_ventana, tercio, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret_pct = close.pct_change() * 100.0

    vol_media = volume.rolling(window=int(vol_ventana), min_periods=int(vol_ventana)).mean()
    vol_ratio = volume / vol_media

    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango

    out = pd.DataFrame(index=df.index)
    out["ret_pct"] = ret_pct
    out["vol_media"] = vol_media
    out["vol_ratio"] = vol_ratio
    out["pos_en_rango"] = pos_en_rango
    out["high"] = high
    return out


def generate_signals(df, caida_pct, vol_mult, vol_ventana, tercio, hold_bars):
    ind = indicators(df, caida_pct, vol_mult, vol_ventana, tercio, hold_bars)

    caida_fuerte = ind["ret_pct"] < -caida_pct
    volumen_anomalo = ind["vol_ratio"] > vol_mult
    cierre_bajo = ind["pos_en_rango"] <= tercio

    entries = (caida_fuerte & volumen_anomalo & cierre_bajo).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    high_vals = ind["high"].to_numpy()
    close_vals = df["close"].to_numpy()
    hold = int(hold_bars)

    for i in entry_idx:
        entry_high = high_vals[i]
        exit_pos = None
        limit = min(i + hold, n - 1)
        for j in range(i + 1, limit + 1):
            if close_vals[j] > entry_high:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit
        exits.iloc[exit_pos] = True

    return entries, exits