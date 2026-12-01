import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (6, 10, "int"),
    "ventana_horas": (2, 6, "int"),
    "ret_max": (0.3, 1.5, "float"),
    "atr_periodo": (10, 30, "int"),
    "hold_bars": (2, 8, "int"),
}


def indicators(df, hora_inicio, ventana_horas, ret_max, atr_periodo, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_periodo, min_periods=atr_periodo).mean()

    bar_return = close - df["open"]

    atr_prev = atr.shift(1)
    bar_return_prev = bar_return.shift(1)
    abs_ret_prev = bar_return_prev.abs()

    hour = df.index.hour
    hora_fin = (hora_inicio + ventana_horas) % 24
    if hora_fin > hora_inicio:
        in_window = (hour >= hora_inicio) & (hour < hora_fin)
    else:
        in_window = (hour >= hora_inicio) | (hour < hora_fin)
    in_window = pd.Series(in_window, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["bar_return_prev"] = bar_return_prev
    out["abs_ret_prev"] = abs_ret_prev
    out["ret_threshold"] = ret_max * atr_prev
    out["in_window"] = in_window.astype(float)
    out["calm_prev_bar"] = (abs_ret_prev < (ret_max * atr_prev)).astype(float)

    return out


def generate_signals(df, hora_inicio, ventana_horas, ret_max, atr_periodo, hold_bars):
    ind = indicators(df, hora_inicio, ventana_horas, ret_max, atr_periodo, hold_bars)

    in_window = ind["in_window"] > 0.5
    calm_prev_bar = ind["calm_prev_bar"] > 0.5
    atr_valid = ind["atr_prev"].notna()

    entries = in_window & calm_prev_bar & atr_valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = df["close"].to_numpy()
    low_vals = df["low"].to_numpy()

    active_until = -1
    entry_low = np.nan

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if active_until >= 0:
            if close_vals[i] < entry_low:
                exits_arr[i] = True
                active_until = -1
            elif i >= active_until:
                exits_arr[i] = True
                active_until = -1

        if active_until < 0 and entries.iloc[i]:
            entry_low = low_vals[i]
            active_until = min(i + hold_bars, n - 1)
            if active_until == i:
                exits_arr[i] = True
                active_until = -1

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits