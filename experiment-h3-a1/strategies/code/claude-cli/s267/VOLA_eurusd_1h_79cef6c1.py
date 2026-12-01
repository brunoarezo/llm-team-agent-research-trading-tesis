import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "mult_exp": (1.2, 3.0, "float"),
    "n_trend": (20, 120, "int"),
    "hold_max": (3, 30, "int"),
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


def indicators(df, atr_n, mult_exp, n_trend, hold_max):
    true_range = _true_range(df)
    atr = true_range.rolling(atr_n).mean()

    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos_in_range = (df["close"] - df["low"]) / bar_range

    sma_trend = df["close"].rolling(n_trend).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["close_pos_in_range"] = close_pos_in_range
    out["sma_trend"] = sma_trend
    return out


def generate_signals(df, atr_n, mult_exp, n_trend, hold_max):
    ind = indicators(df, atr_n, mult_exp, n_trend, hold_max)

    true_range = ind["true_range"]
    atr = ind["atr"]
    close_pos_in_range = ind["close_pos_in_range"]
    sma_trend = ind["sma_trend"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Condiciones evaluadas en la barra t-1 respecto al ATR calculado hasta t-2
    atr_prev2 = atr.shift(1)  # ATR hasta t-2, alineado en el índice de t-1
    expansion_prev = true_range > (mult_exp * atr_prev2)  # true_range de t-1
    lower_third_prev = close_pos_in_range <= (1.0 / 3.0)  # cierre t-1 en tercio inferior

    # Condición evaluada en la barra t
    contraction_curr = true_range < atr
    trend_ok_curr = df["close"] > sma_trend

    # Señal detectada al cierre de la barra t: usa expansion_prev/lower_third_prev
    # (referidas a t-1, ya conocidas) y contraction_curr/trend_ok_curr (de t).
    signal_at_t = (
        expansion_prev.shift(1)
        & lower_third_prev.shift(1)
        & contraction_curr
        & trend_ok_curr
    )

    entry_price_level = df["high"].shift(1)  # máximo de la barra de expansión (t-1)

    signal_arr = signal_at_t.fillna(False).to_numpy()
    high_arr = df["high"].to_numpy()
    close_arr = df["close"].to_numpy()
    target_arr = entry_price_level.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0
    target = np.nan

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            hit_target = (not np.isnan(target)) and (close_arr[i] > target)
            time_out = bars_in_pos >= hold_max
            if hit_target or time_out:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
                target = np.nan
            continue

        # Entrada en apertura de t+1 tras señal confirmada en el cierre de t
        if i > 0 and signal_arr[i - 1]:
            entries_arr[i] = True
            in_position = True
            bars_in_pos = 0
            target = target_arr[i - 1]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits