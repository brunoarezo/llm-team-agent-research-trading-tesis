import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "n_tendencia": (30, 150, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, dia_entrada, n_tendencia, hold_bars):
    close = df["close"]

    media_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)

    # Último close registrado el viernes (dayofweek == 4), propagado hacia
    # adelante solo con información ya conocida (sin mirar al futuro).
    is_friday = dow == 4
    last_friday_close = close.where(is_friday).ffill()
    # El valor de referencia debe ser el del viernes ANTERIOR a la barra
    # actual, nunca el de la barra en curso si esta fuera viernes.
    last_friday_close_prev = last_friday_close.shift(1)

    tendencia_intacta = (close > media_tendencia).astype(float)
    debilidad_inicio_semana = (close < last_friday_close_prev).astype(float)

    out = pd.DataFrame(index=df.index)
    out["media_tendencia"] = media_tendencia
    out["last_friday_close_prev"] = last_friday_close_prev
    out["debilidad_inicio_semana"] = debilidad_inicio_semana
    out["tendencia_intacta"] = tendencia_intacta
    out["dow"] = dow.astype(float)

    return out


def generate_signals(df, dia_entrada, n_tendencia, hold_bars):
    close = df["close"]
    n = len(df)

    ind = indicators(df, dia_entrada, n_tendencia, hold_bars)
    media_tendencia = ind["media_tendencia"]
    last_friday_close_prev = ind["last_friday_close_prev"]
    dow = df.index.dayofweek

    condicion_entrada_barra = (
        (dow == dia_entrada)
        & (close < last_friday_close_prev)
        & (close > media_tendencia)
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # La condición se evalúa con el cierre de la barra actual (ya cerrada) y
    # la entrada se ejecuta en la apertura de la barra siguiente: la señal de
    # "entries" se desplaza una posición hacia adelante en el tiempo (shift
    # positivo, permitido: usa solo información pasada).
    entry_signal = condicion_entrada_barra.shift(1).fillna(False)

    in_position = False
    entry_idx = -1

    entry_pos = np.where(entry_signal.to_numpy())[0]
    entry_set = set(entry_pos.tolist())

    trend_break = (close < media_tendencia).to_numpy()

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if bars_held >= hold_bars or trend_break[i]:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                # No reentrar en la misma barra en que se sale.
                continue

        if (not in_position) and (i in entry_set):
            entries.iloc[i] = True
            in_position = True
            entry_idx = i

    return entries, exits