import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ancla": (6, 10, "int"),
    "lookback_bars": (2, 12, "int"),
    "umbral_atr": (0.1, 1.5, "float"),
    "stop_atr": (0.5, 3.0, "float"),
    "hold_bars": (4, 32, "int"),
}


def indicators(df, hora_ancla, lookback_bars, umbral_atr, stop_atr, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(window=20, min_periods=20).mean()

    price_change = close - close.shift(lookback_bars)
    vol_ma20 = volume.rolling(window=20, min_periods=20).mean()

    is_anchor = pd.Series(
        (df.index.hour == hora_ancla) & (df.index.minute == 0),
        index=df.index,
    )

    out = pd.DataFrame(
        {
            "atr20": atr20,
            "price_change": price_change,
            "vol_ma20": vol_ma20,
            "volume": volume,
            "is_anchor": is_anchor.astype(int),
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_ancla, lookback_bars, umbral_atr, stop_atr, hold_bars):
    ind = indicators(df, hora_ancla, lookback_bars, umbral_atr, stop_atr, hold_bars)

    atr20 = ind["atr20"]
    price_change = ind["price_change"]
    vol_ma20 = ind["vol_ma20"]
    volume = ind["volume"]
    is_anchor = ind["is_anchor"].astype(bool)

    valid = atr20.notna() & vol_ma20.notna() & price_change.notna()
    cond = (
        is_anchor
        & valid
        & (price_change > 0)
        & (price_change > umbral_atr * atr20)
        & (volume > vol_ma20)
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    close_vals = df["close"].values
    low_vals = df["low"].values
    atr_vals = atr20.values
    cond_positions = np.where(cond.values)[0]

    last_exit_pos = -1
    for pos in cond_positions:
        if pos <= last_exit_pos:
            continue

        entries.iloc[pos] = True
        entry_price = close_vals[pos]
        stop_price = entry_price - stop_atr * atr_vals[pos]

        max_hold_pos = min(pos + hold_bars, n - 1)
        exit_pos = max_hold_pos
        for j in range(pos + 1, max_hold_pos + 1):
            if low_vals[j] <= stop_price:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True
        last_exit_pos = exit_pos

    return entries, exits