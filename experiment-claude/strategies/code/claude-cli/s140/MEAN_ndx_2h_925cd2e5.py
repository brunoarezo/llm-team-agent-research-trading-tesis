import pandas as pd
import numpy as np

PARAM_SPACE = {
    "down_n": (2, 6, "int"),
    "sma_n": (30, 150, "int"),
    "drop_min": (0.002, 0.02, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, down_n, sma_n, drop_min, hold_max):
    close = df["close"]

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    diff = close.diff()
    is_down = diff < 0
    # racha de barras bajistas consecutivas terminando en la barra actual
    down_streak = is_down.groupby((~is_down).cumsum()).cumcount()
    down_streak = down_streak.where(is_down, 0)

    cum_return = close / close.shift(down_n) - 1

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["down_streak"] = down_streak
    out["cum_return"] = cum_return
    out["above_sma"] = close > sma
    return out


def generate_signals(df, down_n, sma_n, drop_min, hold_max):
    close = df["close"]
    ind = indicators(df, down_n, sma_n, drop_min, hold_max)

    entry_cond = (
        (ind["down_streak"] >= down_n)
        & ind["above_sma"]
        & (ind["cum_return"] < -drop_min)
    )
    entry_cond = entry_cond.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    bars_in_trade = 0

    close_vals = close.values
    entry_vals = entry_cond.values
    idx = df.index

    for i in range(len(df)):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if close_vals[i] > entry_price or bars_in_trade >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_trade = 0

    return entries, exits