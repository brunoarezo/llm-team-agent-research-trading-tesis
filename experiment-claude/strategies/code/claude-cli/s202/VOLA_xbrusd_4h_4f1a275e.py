import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ret_bars": (3, 15, "int"),
    "caida_umbral": (0.8, 4.0, "float"),
    "tick_frac": (0.4, 1.1, "float"),
    "target_atr": (0.5, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def _atr(df, periodo=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / periodo, adjust=False, min_periods=periodo).mean()


def indicators(df, ret_bars, caida_umbral, tick_frac, target_atr, hold_max):
    atr = _atr(df, 14)

    ret_acum = df["close"] - df["close"].shift(ret_bars)
    ret_acum_atr = ret_acum / atr

    vol_media20 = df["volume"].rolling(20, min_periods=20).mean()
    vol_ratio = df["volume"] / vol_media20

    caida_activa = (ret_acum_atr < -caida_umbral).astype(float)
    contraccion_activa = (vol_ratio < tick_frac).astype(float)
    senal = ((ret_acum_atr < -caida_umbral) & (vol_ratio < tick_frac)).astype(float)

    out = pd.DataFrame(
        {
            "atr": atr,
            "ret_acum_atr": ret_acum_atr,
            "vol_ratio": vol_ratio,
            "caida_activa": caida_activa,
            "contraccion_activa": contraccion_activa,
            "senal_entrada": senal,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ret_bars, caida_umbral, tick_frac, target_atr, hold_max):
    ind = indicators(df, ret_bars, caida_umbral, tick_frac, target_atr, hold_max)

    entries = (ind["senal_entrada"] > 0.5).fillna(False)

    n = len(df)
    close = df["close"].to_numpy(dtype=float)
    atr = ind["atr"].to_numpy(dtype=float)
    entries_arr = entries.to_numpy()

    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_pos:
            bars_held = i - entry_idx
            reached_target = (
                not np.isnan(entry_atr)
                and entry_atr > 0
                and (close[i] - entry_price) >= target_atr * entry_atr
            )
            if reached_target or bars_held >= hold_max:
                exits[i] = True
                in_pos = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan
                continue

        if (not in_pos) and entries_arr[i]:
            in_pos = True
            entry_idx = i
            entry_price = close[i]
            entry_atr = atr[i]

    exits_series = pd.Series(exits, index=df.index)

    return entries, exits_series