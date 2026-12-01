import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "exit_hour": (12, 22, "int"),   # hora (en la zona horaria del índice) de la barra de 30min previa al cierre de la sesión americana
    "H": (4, 40, "int"),            # barras de 30min de mantenimiento fijo (cubre tramo nocturno)
    "m": (0.5, 4.0, "float"),       # múltiplo de ATR para el objetivo de salida
    "A": (5, 30, "int"),            # ventana en barras del ATR
}


def _atr(df, A):
    prev_close = df["close"].shift(1)  # shift posicional simple, sin freq
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=A, min_periods=A).mean()


def indicators(df, exit_hour, H, m, A):
    day = df.index.normalize()
    day_open = df.groupby(day)["open"].transform("first")
    day_cum_return = (df["close"] - day_open) / day_open

    bar_mid = (df["high"] + df["low"]) / 2.0
    below_mid = (df["close"] < bar_mid).astype(float)

    atr = _atr(df, A)

    is_target_hour = (df.index.hour == exit_hour).astype(float)

    return pd.DataFrame(
        {
            "day_cum_return": day_cum_return,
            "below_mid": below_mid,
            "atr": atr,
            "is_target_hour": is_target_hour,
        },
        index=df.index,
    )


def generate_signals(df, exit_hour, H, m, A):
    day = df.index.normalize()
    day_open = df.groupby(day)["open"].transform("first")
    day_cum_return = (df["close"] - day_open) / day_open

    bar_mid = (df["high"] + df["low"]) / 2.0
    below_mid = df["close"] < bar_mid

    atr = _atr(df, A)

    is_target_hour = df.index.hour == exit_hour

    entries_raw = (
        is_target_hour
        & (day_cum_return < 0)
        & below_mid
        & atr.notna()
    )

    n = len(df)
    close = df["close"].to_numpy()
    atr_vals = atr.to_numpy()
    entries_raw_vals = entries_raw.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    target_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = close[i] >= target_price
            time_exit = bars_held >= H
            if hit_target or time_exit:
                exits[i] = True
                in_position = False

        if (not in_position) and entries_raw_vals[i]:
            entries[i] = True
            in_position = True
            entry_idx = i
            target_price = close[i] + m * atr_vals[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s