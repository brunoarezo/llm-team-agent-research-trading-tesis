import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tend": (60, 300, "int"),
    "n_kelt": (10, 40, "int"),
    "k_atr": (1.0, 3.5, "float"),
    "hold_bars": (5, 60, "int"),
}


def _atr(high, low, close, n):
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(span=n, adjust=False, min_periods=n).mean()


def indicators(df, n_tend, n_kelt, k_atr, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    trend_ma = close.rolling(n_tend, min_periods=n_tend).mean()
    kelt_mid = close.ewm(span=n_kelt, adjust=False, min_periods=n_kelt).mean()
    atr = _atr(high, low, close, n_kelt)
    kelt_lower = kelt_mid - k_atr * atr

    out = pd.DataFrame(index=df.index)
    out["trend_ma"] = trend_ma
    out["kelt_mid"] = kelt_mid
    out["atr"] = atr
    out["kelt_lower"] = kelt_lower
    out["close"] = close
    return out


def generate_signals(df, n_tend, n_kelt, k_atr, hold_bars):
    ind = indicators(df, n_tend, n_kelt, k_atr, hold_bars)
    close = df["close"]

    trend_ma = ind["trend_ma"]
    kelt_mid = ind["kelt_mid"]
    kelt_lower = ind["kelt_lower"]

    uptrend = close > trend_ma
    below_lower = close < kelt_lower
    prev_above_lower = (close.shift(1) >= kelt_lower.shift(1))

    entries = uptrend & below_lower & prev_above_lower
    entries = entries.fillna(False)

    valid = trend_ma.notna() & kelt_mid.notna() & kelt_lower.notna()
    entries = entries & valid

    n = len(df)
    exits = pd.Series(False, index=df.index)

    back_above_mid = close > kelt_mid

    in_position = False
    bars_in_pos = 0
    entry_positions = np.where(entries.to_numpy())[0]
    entry_set = set(entry_positions.tolist())

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if bool(back_above_mid.iloc[i]) or bars_in_pos >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
                if i in entry_set:
                    in_position = True
                    bars_in_pos = 0
        else:
            if i in entry_set:
                in_position = True
                bars_in_pos = 0

    return entries, exits