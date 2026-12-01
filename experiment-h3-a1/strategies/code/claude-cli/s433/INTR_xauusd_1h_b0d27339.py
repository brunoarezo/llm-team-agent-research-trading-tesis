import pandas as pd
import numpy as np

# Ventana fija (no es parámetro libre) usada solo para estimar la distribución
# histórica del ATR y así ubicar su decil superior. No mira al futuro: es una
# rolling window trailing.
_ATR_DECILE_WINDOW = 24 * 60  # ~60 días de barras de 1h

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "exit_hour": (3, 13, "int"),
    "ma_len": (20, 300, "int"),
    "atr_len": (5, 90, "int"),
    "max_hold": (3, 20, "int"),
}


def indicators(df, entry_hour, exit_hour, ma_len, atr_len, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    atr_q90 = atr.rolling(_ATR_DECILE_WINDOW, min_periods=atr_len).quantile(0.9)
    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    hour = pd.Series(df.index.hour, index=df.index)
    is_entry_hour = (hour == entry_hour).astype(int)
    is_exit_hour = (hour == exit_hour).astype(int)

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_q90": atr_q90,
            "ma": ma,
            "close_minus_ma": close - ma,
            "is_entry_hour": is_entry_hour,
            "is_exit_hour": is_exit_hour,
        },
        index=df.index,
    )
    # max_hold no genera una serie continua propia (es un conteo de barras
    # usado solo en la lógica de salida de generate_signals), pero se declara
    # aquí para cumplir el contrato de parámetros explícitos.
    out["max_hold_param"] = float(max_hold)
    return out


def generate_signals(df, entry_hour, exit_hour, ma_len, atr_len, max_hold):
    ind = indicators(
        df,
        entry_hour=entry_hour,
        exit_hour=exit_hour,
        ma_len=ma_len,
        atr_len=atr_len,
        max_hold=max_hold,
    )

    hour = pd.Series(df.index.hour, index=df.index)

    entry_cond = (
        (hour == entry_hour)
        & (ind["atr"] < ind["atr_q90"])
        & (df["close"] > ind["ma"])
    )
    exit_hour_cond = hour == exit_hour

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_cond_vals = entry_cond.to_numpy()
    exit_hour_vals = exit_hour_cond.to_numpy()
    n = len(df)

    in_position = False
    bars_held = 0

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_hour_vals[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_cond_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits