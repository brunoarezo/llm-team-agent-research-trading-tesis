import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "comp": (0.25, 0.95, "float"),
    "p": (3, 9, "int"),
    "hold": (6, 20, "int"),
}


def _valid_hour_mask(index):
    # Horas de decision validas: 4, 8, 12, 16 (excluye 0 y 20)
    hours = index.hour
    return (hours == 4) | (hours == 8) | (hours == 12) | (hours == 16)


def indicators(df, comp, p, hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_close = np.log(close)

    # IMPULSO: 6 barras constantes, desde t-p-6 hasta t-p-1
    # impulso_ret = (ln(close[t-p-1]) - ln(close[t-p-7])) / 6
    impulso_ret = (log_close.shift(p + 1) - log_close.shift(p + 7)) / 6.0

    # Rango del impulso: max(high[t-p-6..t-p-1]) - min(low[t-p-6..t-p-1])
    impulso_high = high.shift(p + 1).rolling(window=6, min_periods=6).max()
    impulso_low = low.shift(p + 1).rolling(window=6, min_periods=6).min()
    impulso_rango = impulso_high - impulso_low

    # PAUSA: p barras desde t-p hasta t-1
    pausa_high = high.shift(1).rolling(window=p, min_periods=p).max()
    pausa_low = low.shift(1).rolling(window=p, min_periods=p).min()
    pausa_rango = pausa_high - pausa_low

    # Umbral de estrechez permitido para la pausa
    umbral_pausa = comp * impulso_rango

    # Cierre maximo de la pausa (para condicion de resolucion)
    pausa_close_max = close.shift(1).rolling(window=p, min_periods=p).max()

    # Cierre de referencia del impulso: close[t-p-1]
    close_fin_impulso = close.shift(p + 1)

    hour_ok = pd.Series(_valid_hour_mask(df.index), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["impulso_ret"] = impulso_ret
    out["impulso_rango"] = impulso_rango
    out["pausa_rango"] = pausa_rango
    out["umbral_pausa"] = umbral_pausa
    out["pausa_close_max"] = pausa_close_max
    out["close_fin_impulso"] = close_fin_impulso
    out["hour_ok"] = hour_ok
    return out


def generate_signals(df, comp, p, hold):
    close = df["close"]
    low = df["low"]
    n = len(df)

    ind = indicators(df, comp, p, hold)

    cond_impulso = ind["impulso_ret"] >= 0.0012
    cond_pausa = ind["pausa_rango"] <= ind["umbral_pausa"]
    cond_resol = (close >= ind["pausa_close_max"]) & (close > ind["close_fin_impulso"])
    cond_hora = ind["hour_ok"]

    raw_entry = cond_impulso & cond_pausa & cond_resol & cond_hora
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Nivel de invalidacion S: min de low en ventana constante de 20 barras
    # incluyendo la barra de decision t: [t-19 .. t]
    S_level = low.rolling(window=20, min_periods=20).min()

    hours = df.index.hour
    is_operable = hours != 0  # la barra de las 00:00 no es operable para ejecutar

    in_position = False
    entry_idx = -1
    S = np.nan

    raw_entry_vals = raw_entry.values
    close_vals = close.values
    S_vals = S_level.values
    operable_vals = is_operable

    for t in range(n):
        if not in_position:
            if raw_entry_vals[t]:
                # entrada al cierre de t si operable; si no, se trasladaria
                # a la apertura de la siguiente operable, pero en logica de
                # señal booleana marcamos la entrada en la primera barra
                # operable >= t
                entry_t = t
                if not operable_vals[t]:
                    # buscar siguiente barra operable
                    j = t + 1
                    while j < n and not operable_vals[j]:
                        j += 1
                    entry_t = j if j < n else None
                if entry_t is not None and entry_t < n:
                    entries.iloc[entry_t] = True
                    in_position = True
                    entry_idx = entry_t
                    S = S_vals[t]  # S se congela en la barra de decision t
        else:
            bars_held = t - entry_idx
            if bars_held <= 0:
                continue
            invalidated = close_vals[t] < S
            time_up = bars_held >= hold
            if invalidated or time_up:
                exit_t = t
                if invalidated and not operable_vals[t]:
                    j = t + 1
                    while j < n and not operable_vals[j]:
                        j += 1
                    exit_t = j if j < n else None
                if exit_t is not None and exit_t < n:
                    exits.iloc[exit_t] = True
                    in_position = False
                    entry_idx = -1
                    S = np.nan
                elif time_up:
                    # salvaguarda: si no hay barra operable disponible,
                    # forzamos salida en t
                    exits.iloc[t] = True
                    in_position = False
                    entry_idx = -1
                    S = np.nan

    return entries, exits