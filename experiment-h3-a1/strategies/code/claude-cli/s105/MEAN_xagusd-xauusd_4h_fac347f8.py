import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 100, "int"),
    "k_entry": (1.0, 3.0, "float"),
    "trend_n": (20, 150, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ma_n, k_entry, trend_n, hold_max):
    # df_a = xagusd (instrumento operado), df_b = xauusd (ancla de tendencia)
    close_a = df_a["close"]
    ma = close_a.rolling(window=ma_n, min_periods=ma_n).mean()
    sd = close_a.rolling(window=ma_n, min_periods=ma_n).std()
    lower_band = ma - k_entry * sd

    close_b = df_b["close"]
    gold_ma = close_b.rolling(window=trend_n, min_periods=trend_n).mean()
    gold_ma_prev = gold_ma.shift(trend_n)
    gold_trend_up = gold_ma > gold_ma_prev  # comparaciones con NaN dan False, no leak

    # Alineamos el ancla (calculada sobre xauusd) al índice de xagusd usando
    # solo información ya conocida (forward-fill del último valor pasado).
    gold_ma_aligned = gold_ma.reindex(df_a.index, method="ffill")
    gold_ma_prev_aligned = gold_ma_prev.reindex(df_a.index, method="ffill")
    gold_trend_up_aligned = gold_trend_up.reindex(df_a.index, method="ffill")
    gold_trend_up_aligned = gold_trend_up_aligned.fillna(False).astype(bool)

    out = pd.DataFrame(index=df_a.index)
    out["close_xag"] = close_a
    out["ma"] = ma
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["gold_ma"] = gold_ma_aligned
    out["gold_ma_prev"] = gold_ma_prev_aligned
    out["gold_trend_up"] = gold_trend_up_aligned
    return out


def generate_signals(df_a, df_b, ma_n, k_entry, trend_n, hold_max):
    ind = indicators(df_a, df_b, ma_n, k_entry, trend_n, hold_max)

    idx = df_a.index
    n = len(idx)

    close_v = ind["close_xag"].to_numpy()
    ma_v = ind["ma"].to_numpy()
    lower_v = ind["lower_band"].to_numpy()
    anchor_v = ind["gold_trend_up"].to_numpy()

    # Cruce hacia abajo de la banda inferior: barra previa por encima,
    # barra actual por debajo. Se calcula leyendo arrays (sin mutarlos).
    cross_down = [False] * n
    for i in range(1, n):
        c0, c1 = close_v[i - 1], close_v[i]
        l0, l1 = lower_v[i - 1], lower_v[i]
        if not (np.isnan(c0) or np.isnan(c1) or np.isnan(l0) or np.isnan(l1)):
            cross_down[i] = (c1 < l1) and (c0 >= l0)

    entries_long = [False] * n
    exits_long = [False] * n

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False

            c, m = close_v[i], ma_v[i]
            if not np.isnan(c) and not np.isnan(m) and c >= m:
                exit_now = True
            if not bool(anchor_v[i]):
                exit_now = True
            if bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits_long[i] = True
                in_position = False
                bars_held = 0
        else:
            if cross_down[i] and bool(anchor_v[i]):
                entries_long[i] = True
                in_position = True
                bars_held = 0

    entries_long = pd.Series(entries_long, index=idx, dtype=bool)
    exits_long = pd.Series(exits_long, index=idx, dtype=bool)
    entries_short = pd.Series(False, index=idx, dtype=bool)
    exits_short = pd.Series(False, index=idx, dtype=bool)

    return entries_long, exits_long, entries_short, exits_short