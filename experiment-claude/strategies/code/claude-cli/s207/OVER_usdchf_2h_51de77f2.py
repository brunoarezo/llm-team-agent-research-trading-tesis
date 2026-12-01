import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 21, "int"),
    "atr_n": (5, 30, "int"),
    "rango_max": (0.5, 1.5, "float"),
    "ext_pct": (0.6, 0.95, "float"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, hora_entrada, atr_n, rango_max, ext_pct, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    hl = high - low
    hc = (high - prev_close).abs()
    lc = (low - prev_close).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)

    atr_local = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_median100 = atr_local.rolling(100, min_periods=20).median()

    recent_high = high.rolling(atr_n, min_periods=atr_n).max()
    recent_low = low.rolling(atr_n, min_periods=atr_n).min()
    range_span = (recent_high - recent_low).replace(0, np.nan)
    close_pos = (close - recent_low) / range_span

    recent_low_prev = recent_low.shift(1)

    hour_of_day = df.index.hour
    time_mask = (hour_of_day >= hora_entrada) & (hour_of_day < hora_entrada + 2)
    time_mask = pd.Series(time_mask, index=df.index)

    contraction = atr_local <= (atr_median100 * rango_max)
    no_overext = close_pos <= ext_pct

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr_local"] = atr_local
    out["atr_median100"] = atr_median100
    out["recent_high"] = recent_high
    out["recent_low"] = recent_low
    out["recent_low_prev"] = recent_low_prev
    out["close_pos"] = close_pos
    out["time_mask"] = time_mask.astype(float)
    out["contraction"] = contraction.astype(float)
    out["no_overext"] = no_overext.astype(float)
    return out


def generate_signals(df, hora_entrada, atr_n, rango_max, ext_pct, hold_bars):
    ind = indicators(df, hora_entrada, atr_n, rango_max, ext_pct, hold_bars)

    time_mask = ind["time_mask"].fillna(0).astype(bool)
    contraction = ind["contraction"].fillna(0).astype(bool)
    no_overext = ind["no_overext"].fillna(0).astype(bool)
    recent_low_prev = ind["recent_low_prev"]
    close = df["close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    stop_level = np.nan

    for i in range(n):
        exited_this_bar = False

        if in_position:
            bars_held = i - entry_idx
            c = close.iloc[i]
            if not np.isnan(stop_level) and c < stop_level:
                exits.iloc[i] = True
                in_position = False
                exited_this_bar = True
            elif bars_held >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                exited_this_bar = True

        if not in_position and not exited_this_bar:
            if time_mask.iloc[i] and contraction.iloc[i] and no_overext.iloc[i]:
                sl = recent_low_prev.iloc[i]
                if not np.isnan(sl):
                    entries.iloc[i] = True
                    in_position = True
                    entry_idx = i
                    stop_level = sl

    return entries, exits