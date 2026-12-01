import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "k_sigma": (1.0, 4.0, "float"),
    "tick_ratio": (0.2, 0.9, "float"),
    "close_pos": (0.15, 0.5, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, vol_n, k_sigma, tick_ratio, close_pos, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    returns = close.pct_change()

    # Estadísticos base calculados solo con barras PREVIAS (excluyen la barra
    # actual) para que el propio impulso no infle su propio umbral.
    past_returns = returns.shift(1)
    rolling_std = past_returns.rolling(vol_n, min_periods=vol_n).std()
    return_threshold = -k_sigma * rolling_std

    past_volume = volume.shift(1)
    volume_ma = past_volume.rolling(vol_n, min_periods=vol_n).mean()
    volume_ratio = volume / volume_ma

    bar_range = high - low
    close_position = (close - low) / bar_range.replace(0.0, np.nan)

    cond_return = returns < return_threshold
    cond_volume = volume_ratio < tick_ratio
    cond_close_pos = close_position < close_pos

    out = pd.DataFrame(index=df.index)
    out["returns"] = returns
    out["rolling_std"] = rolling_std
    out["return_threshold"] = return_threshold
    out["volume_ma"] = volume_ma
    out["volume_ratio"] = volume_ratio
    out["close_position"] = close_position
    out["cond_return"] = cond_return
    out["cond_volume"] = cond_volume
    out["cond_close_pos"] = cond_close_pos
    return out


def generate_signals(df, vol_n, k_sigma, tick_ratio, close_pos, hold_bars):
    ind = indicators(df, vol_n, k_sigma, tick_ratio, close_pos, hold_bars)

    entry_condition = (
        ind["cond_return"].fillna(False)
        & ind["cond_volume"].fillna(False)
        & ind["cond_close_pos"].fillna(False)
    ).to_numpy()

    high = df["high"].to_numpy()
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_high = None
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if high[i] > entry_high or bars_held >= hold_bars:
                exits.iat[i] = True
                in_position = False
                entry_high = None
                bars_held = 0

        if not in_position and entry_condition[i]:
            entries.iat[i] = True
            in_position = True
            entry_high = high[i]
            bars_held = 0

    return entries, exits