import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "ma_n": (10, 100, "int"),
    "exit_n": (5, 40, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, don_n, ma_n, exit_n, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de Donchian de la ventana reciente (excluye la barra actual)
    don_high = high.rolling(don_n).max().shift(1)
    don_low_near = low.rolling(don_n).min().shift(1)
    # Suelo del canal en la ventana inmediatamente anterior a la reciente
    don_low_far = low.rolling(don_n).min().shift(1 + don_n)

    # Filtro de tendencia
    ma = close.rolling(ma_n).mean()

    # ATR(14) causal, calculado con el cierre previo
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    # Canal de salida (excluye la barra actual)
    exit_low = low.rolling(exit_n).min().shift(1)

    out = pd.DataFrame(
        {
            "don_high": don_high,
            "don_low_near": don_low_near,
            "don_low_far": don_low_far,
            "ma": ma,
            "atr14": atr14,
            "exit_low": exit_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, don_n, ma_n, exit_n, stop_atr):
    ind = indicators(df, don_n, ma_n, exit_n, stop_atr)
    close = df["close"]
    n = len(df)

    # Condiciones vectorizadas (causales, sin datos futuros)
    entry_cond = (
        (close > ind["don_high"])
        & (ind["don_low_near"] > ind["don_low_far"])
        & (close > ind["ma"])
    ).fillna(False)
    exit_channel_cond = (close < ind["exit_low"]).fillna(False)

    close_vals = close.values
    entry_cond_vals = entry_cond.values
    exit_channel_vals = exit_channel_cond.values
    atr_vals = ind["atr14"].values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    stop_price = np.nan

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i] and not np.isnan(atr_vals[i]):
                entries_arr[i] = True
                in_position = True
                stop_price = close_vals[i] - stop_atr * atr_vals[i]
        else:
            hit_channel = exit_channel_vals[i]
            hit_stop = close_vals[i] < stop_price
            if hit_channel or hit_stop:
                exits_arr[i] = True
                in_position = False
                stop_price = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits