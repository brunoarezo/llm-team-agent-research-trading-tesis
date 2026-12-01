import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_pct": (0.01, 0.08, "float"),
    "vol_mult": (1.2, 3.0, "float"),
    "vol_len": (10, 50, "int"),
    "target_pct": (0.01, 0.06, "float"),
    "hold_max": (3, 48, "int"),
}


def indicators(df, drop_pct, vol_mult, vol_len, target_pct, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    bar_return = close / open_ - 1.0

    avg_volume = volume.rolling(window=vol_len, min_periods=vol_len).mean()
    vol_ratio = volume / avg_volume

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range
    close_position = close_position.fillna(1.0)

    capitulation = (
        (bar_return < -drop_pct)
        & (vol_ratio > vol_mult)
        & (close_position < 0.33)
    )

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["avg_volume"] = avg_volume
    out["vol_ratio"] = vol_ratio
    out["close_position"] = close_position
    out["capitulation"] = capitulation.astype(float)
    return out


def generate_signals(df, drop_pct, vol_mult, vol_len, target_pct, hold_max):
    close = df["close"]
    n = len(df)

    ind = indicators(df, drop_pct, vol_mult, vol_len, target_pct, hold_max)
    capitulation = ind["capitulation"].astype(bool)

    # La condición se evalúa sobre la barra YA CERRADA anterior,
    # por lo que la entrada se dispara en la barra siguiente a la capitulación.
    signal_prev_closed = capitulation.shift(1).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    bars_in_trade = 0

    close_vals = close.values
    signal_vals = signal_prev_closed.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if close_vals[i] > entry_price * (1.0 + target_pct) or bars_in_trade >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_trade = 0
        else:
            if signal_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                bars_in_trade = 0

    return entries, exits