import pandas as pd
import numpy as np

PARAM_SPACE = {
    "short_atr": (3, 15, "int"),
    "squeeze_ratio": (0.3, 0.8, "float"),
    "break_len": (5, 30, "int"),
    "expansion_mult": (1.0, 3.0, "float"),
    "max_hold": (5, 40, "int"),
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


def _atr(df, n):
    tr = _true_range(df)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, short_atr, squeeze_ratio, break_len, expansion_mult, max_hold):
    # La ventana larga del ATR se deriva de los propios parámetros libres
    # (short_atr, break_len), por lo que no añade un parámetro adicional.
    long_window = short_atr + break_len * 4

    short_atr_s = _atr(df, short_atr)
    long_atr_s = _atr(df, long_window)
    squeeze = short_atr_s / long_atr_s

    # Rango y volumen de referencia calculados SOLO con barras anteriores
    # (shift(1) antes del rolling) para no usar la barra actual ni futuras.
    rolling_high_prev = df["high"].shift(1).rolling(break_len, min_periods=break_len).max()
    rolling_low_prev = df["low"].shift(1).rolling(break_len, min_periods=break_len).min()
    vol_avg_prev = df["volume"].shift(1).rolling(break_len, min_periods=break_len).mean()

    bar_range = df["high"] - df["low"]

    out = pd.DataFrame(
        {
            "short_atr": short_atr_s,
            "long_atr": long_atr_s,
            "squeeze": squeeze,
            "rolling_high_prev": rolling_high_prev,
            "rolling_low_prev": rolling_low_prev,
            "vol_avg_prev": vol_avg_prev,
            "bar_range": bar_range,
        },
        index=df.index,
    )
    return out


def generate_signals(df, short_atr, squeeze_ratio, break_len, expansion_mult, max_hold):
    ind = indicators(df, short_atr, squeeze_ratio, break_len, expansion_mult, max_hold)

    squeeze_prev = ind["squeeze"].shift(1)
    short_atr_prev = ind["short_atr"].shift(1)

    compression_ok = squeeze_prev < squeeze_ratio
    breakout_ok = df["close"] > ind["rolling_high_prev"]
    expansion_ok = ind["bar_range"] >= (expansion_mult * short_atr_prev)
    participation_ok = df["volume"] > ind["vol_avg_prev"]

    entry_condition = (
        compression_ok.fillna(False)
        & breakout_ok.fillna(False)
        & expansion_ok.fillna(False)
        & participation_ok.fillna(False)
    )

    invalidation_cond = df["close"] < ind["rolling_low_prev"]

    close = df["close"].to_numpy()
    entry_cond_arr = entry_condition.to_numpy()
    invalid_arr = invalidation_cond.fillna(False).to_numpy()
    short_atr_prev_arr = short_atr_prev.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    stop_price = np.nan
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_cond_arr[i] and not np.isnan(short_atr_prev_arr[i]):
                entries[i] = True
                in_position = True
                entry_price = close[i]
                stop_price = entry_price - expansion_mult * short_atr_prev_arr[i]
                bars_held = 0
        else:
            bars_held += 1
            hit_invalid = bool(invalid_arr[i])
            hit_stop = close[i] < stop_price
            hit_time = bars_held >= max_hold

            if hit_invalid or hit_stop or hit_time:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                stop_price = np.nan
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits