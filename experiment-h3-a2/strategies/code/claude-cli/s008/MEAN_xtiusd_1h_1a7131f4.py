import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "m": (0.5, 3.0, "float"),
    "p": (0.70, 0.99, "float"),
    "target_mult": (0.1, 1.2, "float"),
    "max_bars": (3, 30, "int"),
}


def indicators(df, atr_period, m, p, target_mult, max_bars):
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
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    # caída acumulada de precio en las 2 últimas barras (usa solo datos hasta t)
    cum_drop = close - close.shift(2)
    drop_threshold = -m * atr

    # umbral de volumen de tics: percentil p de las 200 barras PREVIAS (sin la actual)
    vol_pctl_threshold = volume.shift(1).rolling(200, min_periods=200).quantile(p)

    rng = (high - low).replace(0, np.nan)
    range_pos = (close - low) / rng  # posición del cierre dentro del rango de la barra

    out = pd.DataFrame(
        {
            "atr": atr,
            "cum_drop": cum_drop,
            "drop_threshold": drop_threshold,
            "volume": volume,
            "vol_pctl_threshold": vol_pctl_threshold,
            "range_pos": range_pos,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_period, m, p, target_mult, max_bars):
    ind = indicators(df, atr_period, m, p, target_mult, max_bars)
    n = len(df)

    entry_cond = (
        (ind["cum_drop"] < ind["drop_threshold"])
        & (ind["volume"] > ind["vol_pctl_threshold"])
        & (ind["range_pos"] > 0.66)
    ).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    atr_vals = ind["atr"].values
    entry_cond_vals = entry_cond.values

    in_position = False
    entry_high = np.nan
    entry_low = np.nan
    entry_atr = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            take_profit = entry_high + target_mult * entry_atr
            stop_loss = entry_low - 1.0 * entry_atr
            if close[i] > take_profit or close[i] < stop_loss or bars_held >= max_bars:
                exits.iloc[i] = True
                in_position = False
        else:
            if entry_cond_vals[i] and not np.isnan(atr_vals[i]):
                entries.iloc[i] = True
                in_position = True
                entry_high = high[i]
                entry_low = low[i]
                entry_atr = atr_vals[i]
                bars_held = 0

    return entries, exits