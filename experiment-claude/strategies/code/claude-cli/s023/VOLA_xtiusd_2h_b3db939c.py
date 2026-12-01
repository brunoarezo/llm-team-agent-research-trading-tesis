import numpy as np
import pandas as pd

PARAM_SPACE = {
    "N": (20, 100, "int"),
    "V": (1.5, 4.0, "float"),
    "P": (0.4, 0.9, "float"),
    "C": (0.0, 3.0, "float"),
    "H": (4, 24, "int"),
}


def indicators(df, N, V, P, C, H):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    prev_close = close.shift(1)

    # Rango verdadero de cada barra (usa solo datos de la propia barra y el cierre anterior)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Mediana del rango verdadero de las N barras PREVIAS (excluye la barra actual)
    median_tr_prev = tr.shift(1).rolling(N, min_periods=N).median()
    range_ratio = tr / median_tr_prev

    # Posición del cierre dentro del rango de la propia barra
    bar_span = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_span

    # Suelo estructural: mínimo previo de N barras menos C desviaciones típicas del cierre previo
    min_low_prev = low.shift(1).rolling(N, min_periods=N).min()
    std_close_prev = close.shift(1).rolling(N, min_periods=N).std()
    structural_floor = min_low_prev - C * std_close_prev

    bearish = (close < open_).astype(float)

    out = pd.DataFrame(
        {
            "true_range": tr,
            "median_tr_prev": median_tr_prev,
            "range_ratio": range_ratio,
            "close_pos": close_pos,
            "min_low_prev": min_low_prev,
            "std_close_prev": std_close_prev,
            "structural_floor": structural_floor,
            "bearish": bearish,
        },
        index=df.index,
    )
    return out


def generate_signals(df, N, V, P, C, H):
    ind = indicators(df, N, V, P, C, H)
    close = df["close"]

    expansion = ind["range_ratio"] > V
    bearish = ind["bearish"] > 0.5
    absorption = ind["close_pos"] >= P
    not_structural_break = close >= ind["structural_floor"]

    raw_entry = (expansion & bearish & absorption & not_structural_break).fillna(False)
    vol_collapsed = (ind["true_range"] < ind["median_tr_prev"]).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_arr = raw_entry.to_numpy()
    vol_collapsed_arr = vol_collapsed.to_numpy()
    tr_arr = ind["true_range"].to_numpy()
    close_arr = close.to_numpy()

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_tr = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_arr[i]
                entry_tr = tr_arr[i]
        else:
            bars_open = i - entry_idx
            stop_hit = close_arr[i] <= (entry_price - entry_tr)
            time_hit = bars_open >= H
            collapse_hit = vol_collapsed_arr[i]
            if stop_hit or time_hit or collapse_hit:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_tr = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits