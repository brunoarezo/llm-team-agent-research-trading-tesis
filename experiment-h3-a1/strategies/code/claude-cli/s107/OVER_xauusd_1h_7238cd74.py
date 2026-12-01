import numpy as np
import pandas as pd

# Estrategia: prima overnight del oro (xauusd) filtrada por calma en el
# rango de la sesión americana. Se entra al cierre de la sesión americana
# (hora_cierre, por defecto 21:00 UTC) solo si:
#   1) el rango de las ultimas `rango_n` barras, normalizado por el ATR de
#      `atr_n` barras, esta por debajo de `umbral_calma` (no hubo expansion
#      de rango / dislocacion de divisa), y
#   2) el cierre actual esta dentro del rango intercuartilico (25%-75%) de
#      los ultimos `rango_n` cierres (no es un cierre extremo).
# La salida ocurre en la primera barra de la hora HORA_SALIDA (fija, 07:00
# UTC, apertura de la sesion europea) que aparezca dentro de las siguientes
# `hold_bars` barras tras la entrada; si no aparece dentro de esa ventana
# (huecos de fin de semana / datos faltantes), se sale forzosamente en la
# barra `hold_bars` tras la entrada. HORA_SALIDA se deja fija (no como
# parametro libre) para respetar el limite de 5 parametros del contrato.

HORA_SALIDA = 7  # hora UTC de salida (apertura sesion europea), fija

PARAM_SPACE = {
    "rango_n": (5, 30, "int"),
    "atr_n": (5, 30, "int"),
    "umbral_calma": (0.5, 6.0, "float"),
    "hora_cierre": (0, 23, "int"),
    "hold_bars": (4, 30, "int"),
}


def indicators(df, rango_n, atr_n, umbral_calma, hora_cierre, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(atr_n, min_periods=atr_n).mean()

    rolling_high = high.rolling(rango_n, min_periods=rango_n).max()
    rolling_low = low.rolling(rango_n, min_periods=rango_n).min()
    rolling_range = rolling_high - rolling_low

    atr_safe = atr.replace(0.0, np.nan)
    range_norm = rolling_range / atr_safe

    q1 = close.rolling(rango_n, min_periods=rango_n).quantile(0.25)
    q3 = close.rolling(rango_n, min_periods=rango_n).quantile(0.75)

    hour = pd.Series(df.index.hour, index=df.index, dtype=float)

    out = pd.DataFrame(
        {
            "true_range": true_range,
            "atr": atr,
            "rolling_range": rolling_range,
            "range_norm": range_norm,
            "q1": q1,
            "q3": q3,
            "close": close,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, rango_n, atr_n, umbral_calma, hora_cierre, hold_bars):
    ind = indicators(df, rango_n, atr_n, umbral_calma, hora_cierre, hold_bars)

    calma = ind["range_norm"] < umbral_calma
    dentro_iqr = (df["close"] >= ind["q1"]) & (df["close"] <= ind["q3"])
    hora_de_cierre = ind["hour"] == float(hora_cierre)

    entries = (hora_de_cierre & calma & dentro_iqr).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    hours = ind["hour"].values
    hold_bars_int = int(hold_bars)

    entry_positions = np.flatnonzero(entries.values)
    for pos in entry_positions:
        limit = min(pos + hold_bars_int, n - 1)
        if limit <= pos:
            continue
        exit_pos = None
        for j in range(pos + 1, limit + 1):
            if hours[j] == float(HORA_SALIDA):
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit
        exits.iloc[exit_pos] = True

    return entries, exits