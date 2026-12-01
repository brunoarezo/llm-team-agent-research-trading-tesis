import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_len": (10, 35, "int"),
    "buffer_atr": (0.05, 0.35, "float"),
    "trail_atr": (0.4, 3.0, "float"),
}


def _atr(df, length=20):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()


def indicators(df, don_len, buffer_atr, trail_atr):
    close = df["close"]
    high = df["high"]

    atr20 = _atr(df, 20)
    sma100 = close.rolling(100, min_periods=100).mean()

    # Canal superior de don_len barras anteriores a la actual (excluye la barra actual)
    donchian_high = high.shift(1).rolling(don_len, min_periods=don_len).max()
    breakout_level = donchian_high + buffer_atr * atr20

    out = pd.DataFrame(index=df.index)
    out["atr20"] = atr20
    out["sma100"] = sma100
    out["donchian_high"] = donchian_high
    out["breakout_level"] = breakout_level
    out["trail_atr_distance"] = trail_atr * atr20
    return out


def generate_signals(df, don_len, buffer_atr, trail_atr):
    close = df["close"]
    ind = indicators(df, don_len, buffer_atr, trail_atr)

    breakout_level = ind["breakout_level"]
    sma100 = ind["sma100"]
    atr20 = ind["atr20"]

    valid = breakout_level.notna() & sma100.notna() & atr20.notna()

    raw_entry = (close > breakout_level) & (close > sma100) & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    max_close_since_entry = np.nan

    close_vals = close.values
    atr_vals = atr20.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                # señal de entrada en la barra i -> se ejecuta en t+1 (manejado por el motor)
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                max_close_since_entry = close_vals[i]
        else:
            c = close_vals[i]
            if c > max_close_since_entry:
                max_close_since_entry = c

            trail_stop = max_close_since_entry - trail_atr * atr_vals[i]
            hard_stop = entry_price - 3.5 * entry_atr

            if (c <= trail_stop) or (c <= hard_stop):
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                max_close_since_entry = np.nan

    return entries, exits