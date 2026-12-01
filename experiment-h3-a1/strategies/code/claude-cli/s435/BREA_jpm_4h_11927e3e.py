import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "donchian_n": (8, 50, "int"),
    "atr_n": (5, 30, "int"),
    "squeeze_ratio": (0.5, 1.2, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "trail_atr": (1.0, 5.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, donchian_n, atr_n, squeeze_ratio, vol_mult, trail_atr):
    close = df["close"]
    high = df["high"]
    volume = df["volume"]

    tr = _true_range(df)
    atr_short = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_long = tr.rolling(atr_n * 4, min_periods=atr_n * 4).mean()

    # Donchian máximo de las `donchian_n` barras ANTERIORES (excluye la barra actual)
    donchian_high_prev = high.shift(1).rolling(donchian_n, min_periods=donchian_n).max()

    # ATR de la barra anterior (evita usar el ATR de la propia barra de ruptura)
    atr_short_prev = atr_short.shift(1)
    atr_long_prev = atr_long.shift(1)
    squeeze_threshold = squeeze_ratio * atr_long_prev

    vol_ma = volume.rolling(50, min_periods=50).mean()
    vol_ma_prev = vol_ma.shift(1)

    breakout_strength = close - donchian_high_prev
    squeeze_level = atr_short_prev - squeeze_threshold
    vol_ratio = volume / vol_ma_prev

    # Máximo de cierres desde una entrada hipotética: expuesto como referencia continua
    # (se usa rolling simple como proxy visible; la lógica real de trailing se calcula en generate_signals)
    running_close_max = close.cummax()

    out = pd.DataFrame(
        {
            "atr_short": atr_short,
            "atr_long": atr_long,
            "atr_short_prev": atr_short_prev,
            "squeeze_threshold": squeeze_threshold,
            "donchian_high_prev": donchian_high_prev,
            "breakout_strength": breakout_strength,
            "squeeze_level": squeeze_level,
            "vol_ma_prev": vol_ma_prev,
            "vol_ratio": vol_ratio,
            "running_close_max": running_close_max,
            "trail_atr_distance": trail_atr * atr_short,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, atr_n, squeeze_ratio, vol_mult, trail_atr):
    close = df["close"]
    high = df["high"]
    volume = df["volume"]
    n = len(df)

    tr = _true_range(df)
    atr_short = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_long = tr.rolling(atr_n * 4, min_periods=atr_n * 4).mean()

    donchian_high_prev = high.shift(1).rolling(donchian_n, min_periods=donchian_n).max()
    atr_short_prev = atr_short.shift(1)
    atr_long_prev = atr_long.shift(1)

    vol_ma = volume.rolling(50, min_periods=50).mean()
    vol_ma_prev = vol_ma.shift(1)

    cond_breakout = close > donchian_high_prev
    cond_squeeze = atr_short_prev < (squeeze_ratio * atr_long_prev)
    cond_volume = volume > (vol_mult * vol_ma_prev)

    raw_entry = cond_breakout & cond_squeeze & cond_volume
    raw_entry = raw_entry.fillna(False)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    atr_vals = atr_short.values
    entry_vals = raw_entry.values

    in_position = False
    bars_in_trade = 0
    peak_close = -np.inf
    max_hold = 30

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if close_vals[i] > peak_close:
                peak_close = close_vals[i]

            atr_i = atr_vals[i]
            trail_stop_hit = (
                not np.isnan(atr_i) and close_vals[i] < (peak_close - trail_atr * atr_i)
            )
            time_exit = bars_in_trade >= max_hold

            if trail_stop_hit or time_exit:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
                peak_close = -np.inf
                continue

        if (not in_position) and entry_vals[i]:
            entries[i] = True
            in_position = True
            bars_in_trade = 0
            peak_close = close_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits