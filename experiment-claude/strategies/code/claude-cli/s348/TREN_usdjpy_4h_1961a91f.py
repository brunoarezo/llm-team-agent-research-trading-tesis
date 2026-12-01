import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (40, 80, "int"),
    "n_salida": (10, 35, "int"),
    "ma_filtro": (30, 120, "int"),
    "atr_mult": (2.0, 6.0, "float"),
}


def indicators(df, n_entrada, n_salida, ma_filtro, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = close.shift(1).rolling(window=n_entrada, min_periods=n_entrada).max()
    donchian_low = close.shift(1).rolling(window=n_salida, min_periods=n_salida).min()
    ma_filter = close.rolling(window=ma_filtro, min_periods=ma_filtro).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "donchian_low": donchian_low,
            "ma_filter": ma_filter,
            "atr14": atr14,
            "atr_stop_distance": atr14 * atr_mult,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_entrada, n_salida, ma_filtro, atr_mult):
    close = df["close"]
    ind = indicators(df, n_entrada, n_salida, ma_filtro, atr_mult)

    donchian_high = ind["donchian_high"]
    donchian_low = ind["donchian_low"]
    ma_filter = ind["ma_filter"]
    atr_stop_distance = ind["atr_stop_distance"]

    valid = donchian_high.notna() & donchian_low.notna() & ma_filter.notna() & atr_stop_distance.notna()

    entry_signal = (close > donchian_high) & (close > ma_filter) & valid
    donchian_exit_signal = (close < donchian_low) & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_atr_stop_dist = 0.0
    running_max_close = -np.inf

    close_vals = close.values
    entry_sig_vals = entry_signal.values
    donch_exit_vals = donchian_exit_signal.values
    atr_dist_vals = atr_stop_distance.values

    for i in range(n):
        if not in_position:
            if entry_sig_vals[i]:
                entries.iloc[i] = True
                in_position = True
                running_max_close = close_vals[i]
                entry_atr_stop_dist = atr_dist_vals[i]
        else:
            running_max_close = max(running_max_close, close_vals[i])

            atr_stop_hit = (
                not np.isnan(entry_atr_stop_dist)
                and (running_max_close - close_vals[i]) > entry_atr_stop_dist
            )
            exit_signal = donch_exit_vals[i] or atr_stop_hit

            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                running_max_close = -np.inf
                entry_atr_stop_dist = 0.0

    return entries, exits