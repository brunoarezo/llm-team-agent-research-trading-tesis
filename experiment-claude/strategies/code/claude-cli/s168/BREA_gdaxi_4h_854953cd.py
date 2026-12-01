import numpy as np
import pandas as pd

PARAM_SPACE = {
    "donchian_n": (30, 80, "int"),
    "atr_n": (7, 30, "int"),
    "squeeze_pct": (20.0, 60.0, "float"),
    "trail_mult": (1.5, 5.0, "float"),
    "hold_max": (10, 60, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, donchian_n, atr_n, squeeze_pct, trail_mult, hold_max):
    close = df["close"]
    high = df["high"]

    # Canal de Donchian calculado SOLO con barras estrictamente anteriores
    # a la barra evaluada (shift(1) antes del rolling), para no incluir
    # la propia barra de ruptura en su referencia.
    donchian_high = high.shift(1).rolling(donchian_n, min_periods=donchian_n).max()

    atr = _atr(df, atr_n)

    # Percentil móvil del ATR (usando solo información hasta la barra actual,
    # sin mirar el futuro) sobre una ventana de 250 barras.
    atr_percentile_rank = atr.rolling(250, min_periods=atr_n).apply(
        lambda x: (x[:-1] < x[-1]).mean() * 100.0 if len(x) > 1 else np.nan,
        raw=True,
    )

    close_above_channel = close > donchian_high
    prev_close_above_channel = close_above_channel.shift(1)

    atr_prev = atr.shift(1)
    atr_percentile_prev = atr_percentile_rank.shift(1)
    is_squeeze = atr_percentile_prev < squeeze_pct

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["atr"] = atr
    out["atr_percentile_rank"] = atr_percentile_rank
    out["close_above_channel"] = close_above_channel.astype(float)
    out["prev_close_above_channel"] = prev_close_above_channel.astype(float)
    out["is_squeeze"] = is_squeeze.astype(float)
    out["atr_prev"] = atr_prev
    return out


def generate_signals(df, donchian_n, atr_n, squeeze_pct, trail_mult, hold_max):
    ind = indicators(df, donchian_n, atr_n, squeeze_pct, trail_mult, hold_max)
    close = df["close"]

    double_close_breakout = (
        (ind["close_above_channel"] > 0) & (ind["prev_close_above_channel"] > 0)
    )
    squeeze_ok = ind["is_squeeze"] > 0

    entries = (double_close_breakout & squeeze_ok).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    highest_since_entry = -np.inf
    atr_arr = ind["atr"].to_numpy()
    close_arr = close.to_numpy()
    entries_arr = entries.to_numpy()

    for i in range(n):
        if in_position:
            if close_arr[i] > highest_since_entry:
                highest_since_entry = close_arr[i]

            atr_i = atr_arr[i]
            trail_stop = (
                highest_since_entry - trail_mult * atr_i
                if not np.isnan(atr_i)
                else -np.inf
            )

            bars_held = i - entry_idx
            hit_trail = close_arr[i] < trail_stop
            hit_time = bars_held >= hold_max

            if hit_trail or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                highest_since_entry = -np.inf
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i
            highest_since_entry = close_arr[i]

    return entries, exits