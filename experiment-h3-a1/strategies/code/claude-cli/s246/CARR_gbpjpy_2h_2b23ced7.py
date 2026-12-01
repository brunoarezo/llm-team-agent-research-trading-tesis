import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (20, 120, "int"),
    "vol_n": (10, 60, "int"),
    "act_thr": (0.4, 0.9, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, ma_n, vol_n, act_thr, hold_bars):
    close = df["close"]
    volume = df["volume"]

    sma_close = close.rolling(ma_n, min_periods=ma_n).mean()
    sma_vol = volume.rolling(vol_n, min_periods=vol_n).mean()
    act = volume / sma_vol

    regime_on = close > sma_close
    close_down = close < close.shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma_close"] = sma_close
    out["sma_vol"] = sma_vol
    out["act"] = act
    out["regime_on"] = regime_on.astype(float)
    out["close_down"] = close_down.astype(float)
    return out


def generate_signals(df, ma_n, vol_n, act_thr, hold_bars):
    close = df["close"]
    volume = df["volume"]

    sma_close = close.rolling(ma_n, min_periods=ma_n).mean()
    sma_vol = volume.rolling(vol_n, min_periods=vol_n).mean()
    act = volume / sma_vol

    regime_on = close > sma_close
    close_down = close < close.shift(1)

    raw_entries = (regime_on & (act < act_thr) & close_down).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    close_vals = close.values
    sma_vals = sma_close.values
    entry_flags = raw_entries.values

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            regime_broken = not np.isnan(sma_vals[i]) and close_vals[i] < sma_vals[i]
            if bars_in_trade >= hold_bars or regime_broken:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
            continue

        if entry_flags[i]:
            entries.iloc[i] = True
            in_position = True
            bars_in_trade = 0

    return entries, exits