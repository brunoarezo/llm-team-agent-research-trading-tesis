import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_win": (5, 30, "int"),
    "drop_bars": (2, 12, "int"),
    "k_atr": (1.0, 5.0, "float"),
    "trend_win": (50, 400, "int"),
    "tic_mult": (1.0, 4.0, "float"),
}


def indicators(df, atr_win, drop_bars, k_atr, trend_win, tic_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_win, min_periods=atr_win).mean()

    despl = close / close.shift(drop_bars) - 1
    umbral_despl = -k_atr * (atr / close)

    trend_ma = close.rolling(trend_win, min_periods=trend_win).mean()

    vol_ma = volume.rolling(atr_win, min_periods=atr_win).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["despl"] = despl
    out["umbral_despl"] = umbral_despl
    out["trend_ma"] = trend_ma
    out["vol_ma"] = vol_ma
    out["volume"] = volume
    out["close"] = close
    return out


def generate_signals(df, atr_win, drop_bars, k_atr, trend_win, tic_mult):
    ind = indicators(df, atr_win, drop_bars, k_atr, trend_win, tic_mult)
    close = df["close"]

    cascada = ind["despl"] <= ind["umbral_despl"]
    regimen_alcista = close > ind["trend_ma"]
    actividad_forzada = ind["volume"] >= tic_mult * ind["vol_ma"]

    valid = ind["atr"].notna() & ind["despl"].notna() & ind["trend_ma"].notna() & ind["vol_ma"].notna()

    entries = cascada & regimen_alcista & actividad_forzada & valid
    entries = entries.fillna(False)

    target_atr = 3.0
    hold_max = 24
    stop_mult = 2.0

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_close = 0.0
    entry_atr = 0.0
    bars_in_pos = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = ind["atr"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            target_price = entry_close * (1 + target_atr * entry_atr / entry_close)
            stop_price = entry_close * (1 - stop_mult * entry_atr / entry_close)
            if close_arr[i] >= target_price or close_arr[i] <= stop_price or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_pos = False

        if not in_pos and entries_arr[i]:
            in_pos = True
            entry_close = close_arr[i]
            entry_atr = atr_arr[i]
            bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits