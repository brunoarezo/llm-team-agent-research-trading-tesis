import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_periodo": (5, 30, "int"),
    "atr_mult_entrada": (0.6, 2.5, "float"),
    "vol_mult": (1.2, 3.0, "float"),
    "close_decil": (0.05, 0.35, "float"),
    "sma_salida": (5, 20, "int"),
}


def indicators(df, atr_periodo, atr_mult_entrada, vol_mult, close_decil, sma_salida):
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
    atr = tr.rolling(window=atr_periodo, min_periods=atr_periodo).mean().shift(1)

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    bar_return = close - prev_close

    vol_mean = volume.rolling(window=20, min_periods=20).mean().shift(1)
    vol_ratio = volume / vol_mean

    sma_exit = close.rolling(window=sma_salida, min_periods=sma_salida).mean()

    out = pd.DataFrame(
        {
            "atr": atr,
            "close_pos": close_pos,
            "bar_return": bar_return,
            "vol_ratio": vol_ratio,
            "sma_exit": sma_exit,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_periodo, atr_mult_entrada, vol_mult, close_decil, sma_salida):
    ind = indicators(
        df,
        atr_periodo=atr_periodo,
        atr_mult_entrada=atr_mult_entrada,
        vol_mult=vol_mult,
        close_decil=close_decil,
        sma_salida=sma_salida,
    )

    close = df["close"]

    cond_close_pos = ind["close_pos"] < close_decil
    cond_return = ind["bar_return"] < -atr_mult_entrada * ind["atr"]
    cond_vol = ind["vol_ratio"] > vol_mult

    entries = (cond_close_pos & cond_return & cond_vol).fillna(False)

    exit_sma = close > ind["sma_exit"]

    stop_level = close.where(entries).ffill() - atr_mult_entrada * ind["atr"].where(entries).ffill()
    exit_stop = close < stop_level

    max_bars = 5
    in_position = pd.Series(False, index=df.index)
    bars_held = pd.Series(0, index=df.index)
    exits = pd.Series(False, index=df.index)

    holding = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_count = 0

    close_vals = close.values
    entries_vals = entries.values
    sma_vals = ind["sma_exit"].values
    atr_vals = ind["atr"].values
    exits_vals = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if holding:
            bars_count += 1
            c = close_vals[i]
            stop_price = entry_price - atr_mult_entrada * entry_atr
            cond_exit_sma = (not np.isnan(sma_vals[i])) and (c > sma_vals[i])
            cond_exit_time = bars_count >= max_bars
            cond_exit_stop = (not np.isnan(stop_price)) and (c < stop_price)
            if cond_exit_sma or cond_exit_time or cond_exit_stop:
                exits_vals[i] = True
                holding = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_count = 0
                continue

        if (not holding) and entries_vals[i]:
            holding = True
            entry_price = close_vals[i]
            entry_atr = atr_vals[i]
            bars_count = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits