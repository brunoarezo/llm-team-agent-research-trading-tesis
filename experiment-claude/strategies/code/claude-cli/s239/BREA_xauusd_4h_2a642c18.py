import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_don": (10, 40, "int"),
    "n_atr": (5, 30, "int"),
    "ratio_comp": (0.3, 1.3, "float"),
    "n_lag": (5, 60, "int"),
    "k_stop": (1.0, 6.0, "float"),
}


def indicators(df, n_don, n_atr, ratio_comp, n_lag, k_stop):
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
    atr = tr.rolling(n_atr).mean()

    # Donchian de las n_don barras ANTERIORES (excluye la barra actual)
    donchian_high = high.rolling(n_don).max().shift(1)
    donchian_low = low.rolling(n_don).min().shift(1)

    # ATR medido en la barra anterior a la ruptura, y el mismo ATR n_lag barras atrás
    atr_prev = atr.shift(1)
    atr_lag = atr.shift(1 + n_lag)
    contraction_ratio = atr_prev / atr_lag

    out = pd.DataFrame(
        {
            "atr": atr,
            "donchian_high": donchian_high,
            "donchian_low": donchian_low,
            "atr_prev": atr_prev,
            "atr_lag": atr_lag,
            "contraction_ratio": contraction_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_don, n_atr, ratio_comp, n_lag, k_stop):
    ind = indicators(df, n_don, n_atr, ratio_comp, n_lag, k_stop)
    close = df["close"]

    breakout_long = close > ind["donchian_high"]
    contraction_ok = ind["contraction_ratio"] < ratio_comp
    entry_signal = (breakout_long & contraction_ok).fillna(False)

    exit_donchian = (close < ind["donchian_low"]).fillna(False)

    atr = ind["atr"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_arr = entry_signal.to_numpy()
    exit_don_arr = exit_donchian.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()

    in_position = False
    highest_since_entry = -np.inf

    for i in range(n):
        if in_position:
            if close_arr[i] > highest_since_entry:
                highest_since_entry = close_arr[i]

            trailing_stop_hit = False
            atr_val = atr_arr[i]
            if not np.isnan(atr_val):
                trailing_stop_hit = close_arr[i] < (highest_since_entry - k_stop * atr_val)

            if exit_don_arr[i] or trailing_stop_hit:
                exits[i] = True
                in_position = False
                highest_since_entry = -np.inf
                continue

        if not in_position and entry_arr[i]:
            entries[i] = True
            in_position = True
            highest_since_entry = close_arr[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits