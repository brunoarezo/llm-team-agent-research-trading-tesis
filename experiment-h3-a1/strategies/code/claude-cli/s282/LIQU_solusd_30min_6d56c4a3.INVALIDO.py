import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (10, 40, "int"),
    "k_atr": (0.8, 3.5, "float"),
    "vol_mult": (1.3, 4.0, "float"),
    "tp_pct": (0.01, 0.06, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, atr_n, k_atr, vol_mult, tp_pct, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_pct = atr / close

    bar_return = close / open_ - 1.0

    avg_volume = volume.rolling(atr_n, min_periods=atr_n).mean()
    volume_ratio = volume / avg_volume

    bar_range = (high - low).replace(0.0, np.nan)
    close_position = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["atr_pct"] = atr_pct
    out["bar_return"] = bar_return
    out["threshold_return"] = -k_atr * atr_pct
    out["volume_ratio"] = volume_ratio
    out["close_position"] = close_position

    return out


def generate_signals(df, atr_n, k_atr, vol_mult, tp_pct, hold_bars):
    ind = indicators(df, atr_n, k_atr, vol_mult, tp_pct, hold_bars)

    capitulation = (
        (ind["bar_return"] <= ind["threshold_return"])
        & (ind["volume_ratio"] >= vol_mult)
        & (ind["close_position"] <= 0.33)
    )
    capitulation = capitulation.fillna(False)

    # La entrada se ejecuta en la apertura de la barra siguiente a la
    # vela de capitulación ya cerrada.
    entries = capitulation.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = df["close"].to_numpy()
    entries_arr = entries.to_numpy()

    in_position = False
    entry_price = np.nan
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if close[i] > entry_price * (1.0 + tp_pct) or bars_held >= hold_bars:
                exits.iloc[i] = True
                in_position = False

        if not in_position and entries_arr[i]:
            in_position = True
            entry_price = close[i - 1] if i > 0 else close[i]
            entry_idx = i

    if in_position:
        exits.iloc[-1] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits