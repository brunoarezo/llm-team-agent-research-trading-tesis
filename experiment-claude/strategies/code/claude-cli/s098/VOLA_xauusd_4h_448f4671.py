import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_period": (50, 200, "int"),
    "atr_period": (10, 30, "int"),
    "contraction_ratio": (0.4, 0.9, "float"),
    "tp_atr_mult": (0.8, 2.5, "float"),
    "sl_atr_mult": (0.5, 2.0, "float"),
}


def indicators(df, ma_period, atr_period, contraction_ratio, tp_atr_mult, sl_atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    ma = close.rolling(ma_period).mean()

    # Contracción de tres barras: rango de cada una de las últimas 3 barras
    # menor que el rango de la barra que la precede.
    rng_prev = rng.shift(1)
    contracting_now = rng < rng_prev
    contracting_1 = contracting_now.shift(1)
    contracting_2 = contracting_now.shift(2)
    three_bar_contraction = contracting_now & contracting_1 & contracting_2

    avg_rng_3 = (rng + rng.shift(1) + rng.shift(2)) / 3.0
    avg_rng_ratio = avg_rng_3 / atr

    above_ma = close > ma

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["atr"] = atr
    out["ma"] = ma
    out["avg_range_3"] = avg_rng_3
    out["avg_range_ratio"] = avg_rng_ratio
    out["three_bar_contraction"] = three_bar_contraction.astype(float)
    out["above_ma"] = above_ma.astype(float)
    out["contraction_ratio_threshold"] = contraction_ratio
    return out


def generate_signals(df, ma_period, atr_period, contraction_ratio, tp_atr_mult, sl_atr_mult):
    ind = indicators(df, ma_period, atr_period, contraction_ratio, tp_atr_mult, sl_atr_mult)

    entries = (
        (ind["three_bar_contraction"] > 0)
        & (ind["avg_range_ratio"] < contraction_ratio)
        & (ind["above_ma"] > 0)
        & ind["avg_range_ratio"].notna()
        & ind["ma"].notna()
    )

    close = df["close"]
    atr = ind["atr"]

    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    bars_in_trade = 0
    entry_atr = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_in_trade += 1
            price = close_arr[i]
            tp_level = entry_price + tp_atr_mult * entry_atr
            sl_level = entry_price - sl_atr_mult * entry_atr

            hit_tp = price >= tp_level
            hit_sl = price <= sl_level
            hit_time = bars_in_trade >= 20

            if hit_tp or hit_sl or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
                continue

        if (not in_position) and entries_arr[i] and not np.isnan(atr_arr[i]):
            in_position = True
            entry_price = close_arr[i]
            entry_atr = atr_arr[i]
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    entries = entries & entries.notna()

    return entries, exits