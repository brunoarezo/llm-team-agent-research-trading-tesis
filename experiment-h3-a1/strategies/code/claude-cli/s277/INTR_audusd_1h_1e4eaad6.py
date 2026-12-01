import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "hold_bars": (2, 30, "int"),
    "stop_n": (3, 40, "int"),
    "umbral_ret": (-0.05, 0.02, "float"),
}


def indicators(df, hora_entrada, hold_bars, stop_n, umbral_ret):
    close = df["close"]
    low = df["low"]
    idx = df.index

    weekday = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    # Cierre del viernes, propagado hacia adelante solo con información
    # pasada (ffill nunca incorpora datos futuros).
    cierre_viernes_raw = close.where(weekday == 4)
    cierre_viernes_ffill = cierre_viernes_raw.ffill()
    # Se toma con un rezago adicional para usar exclusivamente el último
    # viernes ya cerrado antes de la barra actual.
    ultimo_cierre_viernes = cierre_viernes_ffill.shift(1)

    # Último cierre cerrado disponible antes de la barra actual.
    ultimo_cierre_previo = close.shift(1)

    retorno_acumulado = (ultimo_cierre_previo / ultimo_cierre_viernes) - 1.0

    # Nivel de stop: mínimo de las stop_n barras previas a la entrada
    # (no incluye la barra actual).
    nivel_stop = low.shift(1).rolling(window=stop_n, min_periods=stop_n).min()

    ventana_asiatica = weekday.isin([2, 3]) & (hour == hora_entrada)

    out = pd.DataFrame(index=idx)
    out["retorno_acumulado"] = retorno_acumulado
    out["nivel_stop"] = nivel_stop
    out["ventana_asiatica"] = ventana_asiatica.astype(float)
    out["umbral_ret"] = float(umbral_ret)
    return out


def generate_signals(df, hora_entrada, hold_bars, stop_n, umbral_ret):
    ind = indicators(df, hora_entrada, hold_bars, stop_n, umbral_ret)
    close = df["close"]
    n = len(df)

    condicion_entrada = (
        (ind["ventana_asiatica"] > 0.5)
        & ind["retorno_acumulado"].notna()
        & (ind["retorno_acumulado"] < umbral_ret)
        & ind["nivel_stop"].notna()
    )

    close_vals = close.to_numpy()
    stop_vals = ind["nivel_stop"].to_numpy()
    cond_vals = condicion_entrada.to_numpy()

    entradas = np.zeros(n, dtype=bool)
    salidas = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_pos = 0
    stop_actual = -np.inf

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            if close_vals[i] < stop_actual or barras_en_pos >= hold_bars:
                salidas[i] = True
                en_posicion = False
                barras_en_pos = 0
                stop_actual = -np.inf
            continue

        if cond_vals[i]:
            entradas[i] = True
            en_posicion = True
            barras_en_pos = 0
            stop_actual = stop_vals[i]

    entries = pd.Series(entradas, index=df.index)
    exits = pd.Series(salidas, index=df.index)
    return entries, exits