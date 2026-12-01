import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "ma_n": (5, 60, "int"),
    "hold_bars": (1, 15, "int"),
    "stop_atr": (0.5, 5.0, "float"),
}


def _target_hour(df, hora_entrada):
    # Ancla hora_entrada a la hora de barra realmente presente en los datos
    # (los datos de 4h no necesariamente empiezan en 0:00, así que se busca
    # la hora disponible más cercana en distancia circular de 24h). Esto
    # garantiza que siempre exista una hora de barra que pueda calzar,
    # evitando que el filtro de hora deje la señal sin disparar nunca.
    horas_disponibles = np.sort(pd.unique(df.index.hour))
    dist = np.abs(horas_disponibles - hora_entrada) % 24
    dist = np.minimum(dist, 24 - dist)
    return int(horas_disponibles[np.argmin(dist)])


def indicators(df, hora_entrada, ma_n, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    target_hour = _target_hour(df, hora_entrada)
    is_entry_hour = (df.index.hour == target_hour).astype(float)
    dow = df.index.dayofweek
    is_tue_thu = np.isin(dow, [1, 2, 3]).astype(float)

    close_minus_ma = close - ma
    stop_level = low - stop_atr * atr14
    # hold_bars no genera un indicador continuo propio (es un conteo de barras
    # usado solo en la salida), se expone igualmente como columna constante
    # para dejar trazabilidad del parámetro.
    hold_bars_col = pd.Series(float(hold_bars), index=df.index)

    out = pd.DataFrame(
        {
            "ma": ma,
            "atr14": atr14,
            "close_minus_ma": close_minus_ma,
            "stop_level": stop_level,
            "is_entry_hour": pd.Series(is_entry_hour, index=df.index),
            "is_tue_thu": pd.Series(is_tue_thu, index=df.index),
            "hold_bars_param": hold_bars_col,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, ma_n, hold_bars, stop_atr):
    ind = indicators(df, hora_entrada, ma_n, hold_bars, stop_atr)

    close = df["close"]
    low = df["low"]
    atr14 = ind["atr14"]
    ma = ind["ma"]

    valid = ma.notna() & atr14.notna()
    entry_cond = (
        (ind["is_entry_hour"] > 0)
        & (ind["is_tue_thu"] > 0)
        & (close < ma)
        & valid
    )

    n = len(df)
    close_vals = close.to_numpy()
    low_vals = low.to_numpy()
    atr_vals = atr14.to_numpy()
    entry_cond_vals = entry_cond.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    pos_end = -1

    for i in range(n):
        if not entry_cond_vals[i]:
            continue
        if in_position and i <= pos_end:
            continue

        entries[i] = True
        stop_level = low_vals[i] - stop_atr * atr_vals[i]

        max_j = min(i + hold_bars, n - 1)
        exit_i = max_j
        for j in range(i + 1, max_j + 1):
            if close_vals[j] < stop_level:
                exit_i = j
                break

        exits[exit_i] = True
        in_position = True
        pos_end = exit_i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits