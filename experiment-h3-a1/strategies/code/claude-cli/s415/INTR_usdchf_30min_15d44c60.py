import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "k_barras_previas": (1, 6, "int"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, hora_entrada, k_barras_previas, hold_bars):
    close = df["close"]
    high = df["high"]
    volume = df["volume"]
    hour = df.index.hour

    # Retorno acumulado de las k_barras_previas barras inmediatamente
    # anteriores, ya cerradas (no incluye la barra actual).
    ret_prev = close.shift(1) / close.shift(1 + k_barras_previas) - 1.0

    # Volumen total de esas mismas k_barras_previas barras previas.
    vol_prev = volume.shift(1).rolling(k_barras_previas).sum()

    # Mediana de ese volumen en las 20 ocurrencias previas de la MISMA hora
    # del día (ventana horaria recurrente), sin usar la observación actual.
    vol_median = pd.Series(vol_prev.values, index=df.index).groupby(hour).transform(
        lambda s: s.shift(1).rolling(20, min_periods=5).median()
    )

    # Máximo de las k_barras_previas barras previas (umbral de recuperación
    # de precio usado para la salida anticipada).
    high_prev = high.shift(1).rolling(k_barras_previas).max()

    out = pd.DataFrame(index=df.index)
    out["ret_prev"] = ret_prev
    out["vol_prev"] = vol_prev
    out["vol_median"] = vol_median
    out["high_prev"] = high_prev
    return out


def generate_signals(df, hora_entrada, k_barras_previas, hold_bars):
    ind = indicators(df, hora_entrada, k_barras_previas, hold_bars)

    hour = df.index.hour
    entry_hour = hour == hora_entrada

    cond_ret = ind["ret_prev"] < 0.0
    cond_vol = ind["vol_prev"] < ind["vol_median"]

    entries = (entry_hour & cond_ret & cond_vol).fillna(False)

    exits = pd.Series(False, index=df.index)

    close_vals = df["close"].values
    high_prev_vals = ind["high_prev"].values
    n = len(df)

    entry_positions = np.where(entries.values)[0]

    for i in entry_positions:
        threshold = high_prev_vals[i]
        max_pos = min(i + hold_bars, n - 1)
        exit_pos = max_pos
        if not np.isnan(threshold):
            for j in range(i + 1, max_pos + 1):
                if close_vals[j] >= threshold:
                    exit_pos = j
                    break
        exits.iloc[exit_pos] = True

    return entries, exits