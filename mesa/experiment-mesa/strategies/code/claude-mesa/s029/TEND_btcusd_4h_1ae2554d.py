import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (6, 14, "int"),
    "w": (30, 60, "int"),
    "e": (0.22, 0.38, "float"),
    "hold": (18, 36, "int"),
}


def indicators(df, n, w, e, hold):
    close = df["close"]

    # Techo corto: close[t] es el maximo de los n cierres de t-n+1..t
    rolling_max_n = close.rolling(window=n, min_periods=n).max()
    is_short_top = (close >= rolling_max_n).astype(float)

    # Eficiencia sobre ventana larga e independiente w (w/n >= 2.1 se exige al construir la rejilla)
    net_move = (close - close.shift(w)).abs()
    abs_diffs = close.diff().abs()
    path_sum = abs_diffs.rolling(window=w, min_periods=w).sum()
    er_w = net_move / path_sum.replace(0, np.nan)

    # ATR(14) congelado para el stop
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["rolling_max_n"] = rolling_max_n
    out["is_short_top"] = is_short_top
    out["er_w"] = er_w
    out["atr14"] = atr14
    return out


def generate_signals(df, n, w, e, hold):
    close = df["close"]
    ind = indicators(df, n, w, e, hold)

    is_short_top = ind["is_short_top"] == 1.0
    er_ok = ind["er_w"] >= e

    # Hora de broker: se infiere del indice de tiempo; excluye barras de 00:00
    hour = pd.Series(df.index, index=df.index).apply(lambda ts: ts.hour)
    not_midnight = hour != 0

    entries = (is_short_top & er_ok & not_midnight).fillna(False)

    atr_at_entry = ind["atr14"].copy()
    entry_close = close.copy()

    n_bars = len(df)
    exits = pd.Series(False, index=df.index)

    hard_cap = 48
    stop_mult = 2.0

    in_position = False
    entry_idx = None
    entry_price = None
    entry_atr = None

    idx_list = df.index
    hour_arr = hour.values
    close_arr = close.values
    entries_arr = entries.values

    exit_flags = np.zeros(n_bars, dtype=bool)

    for i in range(n_bars):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                entry_idx = i
                entry_price = close_arr[i]
                entry_atr = atr_at_entry.iloc[i]
                # no se puede entrar y salir en la misma barra
            continue

        bars_held = i - entry_idx
        stop_level = (
            entry_price - stop_mult * entry_atr
            if pd.notna(entry_atr)
            else -np.inf
        )

        stop_hit = close_arr[i] < stop_level
        hold_hit = bars_held >= hold
        cap_hit = bars_held >= hard_cap

        should_exit = stop_hit or hold_hit or cap_hit

        if should_exit:
            # Regla de la barra de medianoche: posterga la salida si cae en hora 00:00
            if hour_arr[i] == 0 and i + 1 < n_bars:
                continue
            exit_flags[i] = True
            in_position = False
            entry_idx = None
            entry_price = None
            entry_atr = None

    exits = pd.Series(exit_flags, index=idx_list)

    entries = entries & ~exits

    return entries, exits