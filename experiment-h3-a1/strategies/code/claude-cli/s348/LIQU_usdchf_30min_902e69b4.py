import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mult_tics": (1.1, 3.0, "float"),
    "frac_mecha": (0.1, 0.6, "float"),
    "hold_bars": (3, 20, "int"),
    "stop_atr": (0.5, 3.0, "float"),
    "ventana_tics": (10, 60, "int"),
}


def indicators(df, mult_tics, frac_mecha, hold_bars, stop_atr, ventana_tics):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    bearish = (close < open_).astype(float)
    two_bearish = bearish + bearish.shift(1)

    vol_media = volume.rolling(ventana_tics, min_periods=ventana_tics).mean()
    vol_ratio = volume / vol_media

    rango = (high - low).replace(0, np.nan)
    mecha_inf = np.minimum(open_, close) - low
    mecha_inf_frac = mecha_inf / rango

    cierre_mitad_alta = (close - low) / rango

    atr = (high - low).rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["two_bearish_count"] = two_bearish
    out["vol_ratio"] = vol_ratio
    out["mecha_inf_frac"] = mecha_inf_frac
    out["cierre_mitad_alta"] = cierre_mitad_alta
    out["atr"] = atr
    return out


def generate_signals(df, mult_tics, frac_mecha, hold_bars, stop_atr, ventana_tics):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]
    n = len(df)

    ind = indicators(df, mult_tics, frac_mecha, hold_bars, stop_atr, ventana_tics)

    bearish = close < open_
    two_bearish = bearish & bearish.shift(1).fillna(False)

    vol_signal = ind["vol_ratio"] > mult_tics
    mecha_signal = ind["mecha_inf_frac"] > frac_mecha
    cierre_signal = ind["cierre_mitad_alta"] > 0.5

    entry_signal = (two_bearish & vol_signal & mecha_signal & cierre_signal).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    atr = ind["atr"]

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    entry_low_stop = np.nan

    high_vals = high.values
    low_vals = low.values
    close_vals = close.values
    entry_signal_vals = entry_signal.values
    atr_vals = atr.values

    for i in range(n):
        if not in_position:
            if entry_signal_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_high = high_vals[i]
                atr_val = atr_vals[i]
                entry_low_stop = low_vals[i] - stop_atr * atr_val if not np.isnan(atr_val) else -np.inf
        else:
            bars_held = i - entry_idx
            recovered = close_vals[i] > entry_high
            stopped = low_vals[i] < entry_low_stop
            timed_out = bars_held >= hold_bars

            if recovered or stopped or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
                entry_low_stop = np.nan

    return entries, exits