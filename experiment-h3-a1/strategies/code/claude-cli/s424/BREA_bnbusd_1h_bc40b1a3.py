import pandas as pd
import numpy as np

PARAM_SPACE = {
    "channel_n": (30, 120, "int"),
    "min_vol": (0.001, 0.008, "float"),
    "trail_atr": (1.5, 5.0, "float"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, channel_n, min_vol, trail_atr):
    close = df["close"]

    atr24 = _atr(df, 24)
    vol_ratio = atr24 / close

    # Máximo de las channel_n barras anteriores (sin incluir la actual)
    channel_high = close.shift(1).rolling(channel_n, min_periods=channel_n).max()
    # Mínimo de las channel_n/2 barras previas (sin incluir la actual), para ruptura fallida
    half_n = max(2, channel_n // 2)
    channel_low_half = close.shift(1).rolling(half_n, min_periods=half_n).min()

    out = pd.DataFrame(index=df.index)
    out["atr24"] = atr24
    out["vol_ratio"] = vol_ratio
    out["channel_high"] = channel_high
    out["channel_low_half"] = channel_low_half
    return out


def generate_signals(df, channel_n, min_vol, trail_atr):
    close = df["close"]
    ind = indicators(df, channel_n, min_vol, trail_atr)

    atr24 = ind["atr24"]
    vol_ratio = ind["vol_ratio"]
    channel_high = ind["channel_high"]
    channel_low_half = ind["channel_low_half"]

    raw_entry = (close > channel_high) & (vol_ratio > min_vol)
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    highest_close_since_entry = np.nan

    close_vals = close.values
    atr_vals = atr24.values
    low_half_vals = channel_low_half.values
    entry_sig = raw_entry.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_sig[i]:
                in_position = True
                highest_close_since_entry = close_vals[i]
                entries_arr[i] = True
        else:
            # actualizar máximo de cierres desde la entrada (incluyendo la barra actual)
            if close_vals[i] > highest_close_since_entry:
                highest_close_since_entry = close_vals[i]

            atr_now = atr_vals[i]
            failed_breakout_level = low_half_vals[i]

            trail_stop = (
                highest_close_since_entry - trail_atr * atr_now
                if not np.isnan(atr_now)
                else np.nan
            )

            exit_trailing = (not np.isnan(trail_stop)) and (close_vals[i] < trail_stop)
            exit_failed = (not np.isnan(failed_breakout_level)) and (
                close_vals[i] < failed_breakout_level
            )

            if exit_trailing or exit_failed:
                exits_arr[i] = True
                in_position = False
                highest_close_since_entry = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits