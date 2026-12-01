import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 30, "int"),
    "drop_atr": (0.2, 2.0, "float"),
    "vol_mult": (1.1, 3.5, "float"),
    "trend_n": (15, 90, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, atr_n, drop_atr, vol_mult, trend_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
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
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # "Retorno de la barra" en unidades de precio (mismas unidades que ATR),
    # no en porcentaje: así el umbral -drop_atr*ATR es comparable.
    bar_return = close - open_

    rng = high - low
    rng_safe = rng.where(rng > 0, np.nan)
    close_pos = (close - low) / rng_safe

    vol_ma50 = volume.shift(1).rolling(50, min_periods=50).mean()
    vol_ratio = volume / vol_ma50

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()

    drop_threshold = -drop_atr * atr

    out = pd.DataFrame(
        {
            "atr": atr,
            "bar_return": bar_return,
            "close_pos": close_pos,
            "vol_ratio": vol_ratio,
            "sma_trend": sma_trend,
            "drop_threshold": drop_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, drop_atr, vol_mult, trend_n, hold_max):
    ind = indicators(df, atr_n, drop_atr, vol_mult, trend_n, hold_max)

    raw_entry = (
        (ind["bar_return"] < ind["drop_threshold"])
        & (ind["close_pos"] < 0.25)
        & (ind["vol_ratio"] > vol_mult)
        & (df["close"] > ind["sma_trend"])
    ).fillna(False)

    entries = pd.Series(False, index=df.index, dtype=bool)
    exits = pd.Series(False, index=df.index, dtype=bool)

    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    atr = ind["atr"].to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    n = len(df)
    in_position = False
    entry_target = None
    entry_stop = None
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_target = close[i] > entry_target
            hit_stop = close[i] < entry_stop
            hit_time = bars_held >= hold_max
            if hit_target or hit_stop or hit_time:
                exits.iat[i] = True
                in_position = False
                entry_target = None
                entry_stop = None
                bars_held = 0
        else:
            if raw_entry_vals[i] and not np.isnan(atr[i]):
                entries.iat[i] = True
                in_position = True
                entry_target = high[i]
                entry_stop = low[i] - 0.5 * atr[i]
                bars_held = 0

    return entries, exits