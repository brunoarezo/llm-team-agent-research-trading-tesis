import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 90, "int"),
    "contrac_n": (5, 25, "int"),
    "contrac_q": (0.6, 1.6, "float"),
    "atr_n": (7, 30, "int"),
    "stop_atr": (2.0, 6.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, donchian_n, contrac_n, contrac_q, atr_n, stop_atr):
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # Máximo/mínimo de Donchian usando cierres anteriores (excluida la barra actual)
    donchian_high = close.shift(1).rolling(window=donchian_n, min_periods=donchian_n).max()

    half_n = max(1, donchian_n // 2)
    donchian_low_half = close.shift(1).rolling(window=half_n, min_periods=half_n).min()

    # Contracción previa: rango medio verdadero de las contrac_n barras
    # anteriores a la ruptura (excluida la barra actual)
    tr_prev = tr.shift(1)
    avg_range_prev = tr_prev.rolling(window=contrac_n, min_periods=contrac_n).mean()
    atr_prev = atr.shift(1)
    contraction_ratio = avg_range_prev / atr_prev

    is_contracted = contraction_ratio < contrac_q

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["donchian_high"] = donchian_high
    out["donchian_low_half"] = donchian_low_half
    out["avg_range_prev"] = avg_range_prev
    out["contraction_ratio"] = contraction_ratio
    out["is_contracted"] = is_contracted.astype(float)
    return out


def generate_signals(df, donchian_n, contrac_n, contrac_q, atr_n, stop_atr):
    close = df["close"]
    ind = indicators(df, donchian_n, contrac_n, contrac_q, atr_n, stop_atr)

    donchian_high = ind["donchian_high"]
    donchian_low_half = ind["donchian_low_half"]
    is_contracted = ind["is_contracted"] > 0.5
    atr = ind["atr"]

    breakout = close > donchian_high
    entries_raw = (breakout & is_contracted).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    running_max = np.nan

    close_vals = close.values
    entries_raw_vals = entries_raw.values
    donchian_low_half_vals = donchian_low_half.values
    atr_vals = atr.values

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        price = close_vals[i]

        if in_position:
            running_max = price if np.isnan(running_max) else max(running_max, price)

            trail_stop_level = donchian_low_half_vals[i]
            atr_i = atr_vals[i]

            hit_trailing = (
                not np.isnan(trail_stop_level) and price < trail_stop_level
            )
            hit_atr_stop = (
                not np.isnan(atr_i) and not np.isnan(running_max)
                and price < running_max - stop_atr * atr_i
            )

            if hit_trailing or hit_atr_stop:
                exits_out[i] = True
                in_position = False
                running_max = np.nan
            continue

        if entries_raw_vals[i]:
            entries_out[i] = True
            in_position = True
            running_max = price

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits