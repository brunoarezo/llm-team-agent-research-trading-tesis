import pandas as pd
import numpy as np

PARAM_SPACE = {
    "expansion_mult": (1.0, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "trend_n": (50, 250, "int"),
    "hold_bars": (1, 15, "int"),
}


def indicators(df, expansion_mult, atr_n, trend_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # ATR calculado con barras ya cerradas y desplazado una barra: al evaluar
    # la barra actual comparamos su rango verdadero contra el ATR conocido
    # HASTA la barra anterior, sin auto-referencia ni información futura.
    atr = true_range.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_prev = atr.shift(1)
    atr_prev_safe = atr_prev.replace(0, np.nan)

    trend_ma = close.rolling(window=trend_n, min_periods=trend_n).mean()

    range_ratio = true_range / atr_prev_safe
    close_open_diff = close - open_
    close_vs_trend = close - trend_ma

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["trend_ma"] = trend_ma
    out["range_ratio"] = range_ratio
    out["close_open_diff"] = close_open_diff
    out["close_vs_trend"] = close_vs_trend
    return out


def generate_signals(df, expansion_mult, atr_n, trend_n, hold_bars):
    ind = indicators(df, expansion_mult, atr_n, trend_n, hold_bars)

    close = df["close"]
    open_ = df["open"]

    bearish_expansion = (ind["range_ratio"] > expansion_mult) & (close < open_)
    long_structure_intact = close > ind["trend_ma"]

    entry_signal = (bearish_expansion & long_structure_intact).fillna(False)

    # Copias explícitas y escribibles: nunca se muta una vista de solo
    # lectura devuelta por pandas (evita "assignment destination is read-only").
    entries_arr = entry_signal.to_numpy(copy=True).astype(bool)
    high_arr = df["high"].to_numpy(copy=True).astype(float)
    close_arr = close.to_numpy(copy=True).astype(float)

    n = len(df)
    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar_high = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if close_arr[i] > entry_bar_high or bars_held >= hold_bars:
                exits_out[i] = True
                in_position = False
                continue

        if (not in_position) and entries_arr[i]:
            entries_out[i] = True
            in_position = True
            entry_bar_high = high_arr[i]
            bars_held = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)
    return entries, exits