import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_sigma": (0.5, 3.0, "float"),
    "n_vol": (10, 60, "int"),
    "range_mult": (0.5, 2.5, "float"),
    "hold_bars": (1, 20, "int"),
}


def indicators(df, k_sigma, n_vol, range_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)

    # Rango verdadero de cada barra (true range), sin usar información futura.
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # Retorno de la barra.
    ret = close.pct_change()

    # Volatilidad y rango "normal" calculados con barras estrictamente
    # anteriores a la actual (shift(1) antes del rolling), para que el propio
    # movimiento evaluado no infle su propio umbral.
    vol_prev = ret.shift(1).rolling(n_vol, min_periods=n_vol).std()
    range_median_prev = true_range.shift(1).rolling(n_vol, min_periods=n_vol).median()

    bar_range = high - low
    close_pos = pd.Series(
        np.where(bar_range > 0, (close - low) / bar_range, np.nan),
        index=df.index,
    )

    ret_threshold = k_sigma * vol_prev
    range_threshold = range_mult * range_median_prev

    cond_a = (ret < 0) & (ret.abs() > ret_threshold)
    cond_b = true_range <= range_threshold
    cond_c = close_pos <= (1.0 / 3.0)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["ret"] = ret
    out["vol_prev"] = vol_prev
    out["ret_threshold"] = ret_threshold
    out["range_median_prev"] = range_median_prev
    out["range_threshold"] = range_threshold
    out["close_pos"] = close_pos
    out["cond_a"] = cond_a.fillna(False).astype(bool)
    out["cond_b"] = cond_b.fillna(False).astype(bool)
    out["cond_c"] = cond_c.fillna(False).astype(bool)
    out["signal_bar"] = (out["cond_a"] & out["cond_b"] & out["cond_c"]).astype(bool)

    return out


def generate_signals(df, k_sigma, n_vol, range_mult, hold_bars):
    ind = indicators(df, k_sigma, n_vol, range_mult, hold_bars)
    signal_bar = ind["signal_bar"].to_numpy(dtype=bool)
    high_vals = df["high"].to_numpy(dtype=float)
    close_vals = df["close"].to_numpy(dtype=float)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    target_high = np.nan

    for i in range(n):
        just_exited = False

        if in_position:
            bars_held += 1
            if close_vals[i] > target_high or bars_held >= hold_bars:
                exits[i] = True
                in_position = False
                bars_held = 0
                target_high = np.nan
                just_exited = True

        if (not in_position) and (not just_exited) and signal_bar[i]:
            entries[i] = True
            in_position = True
            bars_held = 0
            target_high = high_vals[i]

    entries_s = pd.Series(entries, index=df.index, dtype=bool)
    exits_s = pd.Series(exits, index=df.index, dtype=bool)

    return entries_s, exits_s