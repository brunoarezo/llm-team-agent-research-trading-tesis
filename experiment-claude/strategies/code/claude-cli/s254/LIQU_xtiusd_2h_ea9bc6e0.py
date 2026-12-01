import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_win": (10, 50, "int"),
    "tics_mult": (1.3, 4.0, "float"),
    "atr_n": (5, 30, "int"),
    "atr_mult": (0.3, 2.5, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, vol_win, tics_mult, atr_n, atr_mult, hold_max):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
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

    # ATR calculado exclusivamente con barras anteriores a la actual.
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_prev = atr.shift(1)

    # Volumen medio de referencia, tampoco incluye la barra actual.
    avg_volume = volume.shift(1).rolling(vol_win, min_periods=vol_win).mean()
    tics_rel = volume / avg_volume

    body_bear = open_ - close  # positivo cuanto más bajista es la barra
    bearish_max10 = body_bear.rolling(10, min_periods=10).max()

    shock = (
        (tics_rel > tics_mult)
        & (close < open_)
        & (body_bear > atr_mult * atr_prev)
        & (body_bear >= bearish_max10)
    ).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["tics_rel"] = tics_rel
    out["atr_prev"] = atr_prev
    out["body_bear"] = body_bear
    out["bearish_max10"] = bearish_max10
    out["shock"] = shock.astype(float)
    return out


def generate_signals(df, vol_win, tics_mult, atr_n, atr_mult, hold_max):
    ind = indicators(df, vol_win, tics_mult, atr_n, atr_mult, hold_max)
    shock = ind["shock"].astype(bool).to_numpy()
    atr_prev = ind["atr_prev"].to_numpy()

    open_ = df["open"].to_numpy()
    close_ = df["close"].to_numpy()
    low_ = df["low"].to_numpy()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    shock_open = np.nan
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            exit_now = False
            if close_[i] > shock_open:
                exit_now = True
            elif close_[i] < stop_level:
                exit_now = True
            elif bars_in_trade >= hold_max:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                shock_open = np.nan
                stop_level = np.nan
        else:
            if i > 0 and shock[i - 1] and not math.isnan(atr_prev[i - 1]):
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                shock_open = open_[i - 1]
                shock_low = low_[i - 1]
                stop_level = shock_low - 0.5 * atr_prev[i - 1]

    return entries, exits