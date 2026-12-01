import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "range_mult": (1.2, 4.0, "float"),
    "lookback": (5, 40, "int"),
    "hold_max": (3, 30, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, atr_n, range_mult, lookback, hold_max, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_close_bar = close.shift(1)
    prev_range = prev_high - prev_low

    # ATR de referencia calculado ANTES de la barra extrema, para no
    # contaminarlo con el propio rango que estamos midiendo.
    prev_atr = atr.shift(2)
    range_ratio = prev_range / prev_atr

    # posicion del cierre dentro de su propio rango (0 = minimo, 1 = maximo)
    pos_in_range = (prev_close_bar - prev_low) / (prev_high - prev_low)

    # minimo de las 'lookback' barras ANTERIORES a la barra extrema,
    # excluyendo esa barra (shift(2)) para que su propio minimo no
    # contamine el umbral de ruptura.
    prior_min_low = low.shift(2).rolling(lookback).min()

    sma = close.rolling(lookback).mean()

    out = pd.DataFrame(
        {
            "atr": atr,
            "prev_range": prev_range,
            "prev_atr": prev_atr,
            "range_ratio": range_ratio,
            "pos_in_range": pos_in_range,
            "prior_min_low": prior_min_low,
            "sma": sma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, range_mult, lookback, hold_max, stop_atr):
    ind = indicators(df, atr_n, range_mult, lookback, hold_max, stop_atr)

    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_close_bar = close.shift(1)

    cond_range = ind["prev_range"] > (range_mult * ind["prev_atr"])
    cond_weak_close = prev_close_bar <= (prev_low + (prev_high - prev_low) / 3.0)
    cond_breakdown = prev_close_bar < ind["prior_min_low"]

    raw_entry = (cond_range & cond_weak_close & cond_breakdown).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    open_vals = open_.values
    sma_vals = ind["sma"].values
    atr_vals = ind["atr"].values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = open_vals[i]
                entry_atr = atr_vals[i - 1] if i - 1 >= 0 else np.nan
        else:
            bars_held = i - entry_idx
            sma_prev = sma_vals[i - 1] if i - 1 >= 0 else np.nan
            close_prev = close_vals[i - 1] if i - 1 >= 0 else np.nan

            reverted = (
                not np.isnan(sma_prev)
                and not np.isnan(close_prev)
                and close_prev > sma_prev
            )

            stopped = False
            if not np.isnan(entry_atr) and not np.isnan(close_prev):
                stop_level = entry_price - stop_atr * entry_atr
                stopped = close_prev < stop_level

            timed_out = bars_held >= hold_max

            if reverted or stopped or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan

    return entries, exits