import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (4, 16, "int"),
    "atr_n": (8, 30, "int"),
    "k": (0.5, 2.5, "float"),
    "vol_max": (1.5, 4.0, "float"),
    "hold_max": (4, 24, "int"),
}


def _session_mask(index):
    # Ventana amplia de sesión asiática (UTC): 00:00 a 07:00
    hours = index.hour
    return (hours >= 0) & (hours < 7)


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n, atr_n, k, vol_max, hold_max):
    close = df["close"]
    volume = df["volume"]

    tr = _true_range(df)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    ref_close = close.shift(n)
    drawdown = ref_close - close  # positivo si cayó respecto a hace n barras
    drawdown_atr = drawdown / atr.replace(0, np.nan)

    vol_ma = volume.rolling(window=atr_n, min_periods=atr_n).mean()
    vol_ratio = volume / vol_ma.replace(0, np.nan)

    atr_median = atr.rolling(window=atr_n, min_periods=atr_n).median()
    atr_ratio = atr / atr_median.replace(0, np.nan)

    session = _session_mask(df.index).astype(int)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ref_close"] = ref_close
    out["drawdown_atr"] = drawdown_atr
    out["vol_ratio"] = vol_ratio
    out["atr_ratio"] = atr_ratio
    out["session"] = session
    return out


def generate_signals(df, n, atr_n, k, vol_max, hold_max):
    close = df["close"]
    ind = indicators(df, n, atr_n, k, vol_max, hold_max)

    session = ind["session"].astype(bool)
    retroceso_ok = ind["drawdown_atr"] > k
    tics_agotados = ind["vol_ratio"] < 1.0
    no_crisis = ind["atr_ratio"] <= vol_max

    valid = session & retroceso_ok & tics_agotados & no_crisis
    valid = valid.fillna(False)

    ref_close = ind["ref_close"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_ref_close = np.nan
    n_bars = len(df)

    valid_arr = valid.to_numpy()
    close_arr = close.to_numpy()
    ref_close_arr = ref_close.to_numpy()

    for i in range(n_bars):
        if not in_position:
            if valid_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_ref_close = ref_close_arr[i]
        else:
            bars_held = i - entry_idx
            recovered = (not np.isnan(entry_ref_close)) and (close_arr[i] >= entry_ref_close)
            timed_out = bars_held >= hold_max
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_ref_close = np.nan

    return entries, exits