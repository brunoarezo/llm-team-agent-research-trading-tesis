import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_tendencia": (10, 80, "int"),
    "hora_entrada": (12, 20, "int"),
    "hora_salida": (0, 8, "int"),
    "stop_atr": (1.0, 5.0, "float"),
    "n_atr": (5, 30, "int"),
}


def _atr(df, n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, n_tendencia, hora_entrada, hora_salida, stop_atr, n_atr):
    close = df["close"]

    sma_tendencia = close.rolling(n_tendencia, min_periods=n_tendencia).mean().shift(1)
    atr = _atr(df, n_atr)

    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    es_viernes_hora_entrada = ((dow == 4) & (hour == hora_entrada)).astype(int)
    es_lunes_hora_salida = ((dow == 0) & (hour == hora_salida)).astype(int)

    out = pd.DataFrame(
        {
            "sma_tendencia": sma_tendencia,
            "atr": atr,
            "es_viernes_hora_entrada": es_viernes_hora_entrada,
            "es_lunes_hora_salida": es_lunes_hora_salida,
        },
        index=idx,
    )
    return out


def generate_signals(df, n_tendencia, hora_entrada, hora_salida, stop_atr, n_atr):
    close = df["close"]
    idx = df.index
    n = len(df)

    ind = indicators(df, n_tendencia, hora_entrada, hora_salida, stop_atr, n_atr)
    sma_tendencia = ind["sma_tendencia"]
    atr = ind["atr"]

    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    filtro_regimen = close > sma_tendencia
    condicion_entrada = (dow == 4) & (hour == hora_entrada) & filtro_regimen
    condicion_entrada = condicion_entrada.fillna(False)

    hold_max = n_tendencia * 4  # tope de seguridad ligado a un parámetro existente,
    # amplio para no limitar el horizonte semanal habitual

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    entrada_precio = np.nan
    barras_en_posicion = 0

    close_vals = close.values
    dow_vals = dow.values
    hour_vals = hour.values
    atr_vals = atr.values
    cond_entrada_vals = condicion_entrada.values

    for i in range(n):
        if not en_posicion:
            if cond_entrada_vals[i]:
                entries[i] = True
                en_posicion = True
                entrada_precio = close_vals[i]
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salida_horario = (dow_vals[i] == 0) and (hour_vals[i] == hora_salida)

            atr_actual = atr_vals[i]
            stop_activado = False
            if not math.isnan(atr_actual) and not math.isnan(entrada_precio):
                nivel_stop = entrada_precio - stop_atr * atr_actual
                if close_vals[i] < nivel_stop:
                    stop_activado = True

            tope_alcanzado = barras_en_posicion >= hold_max

            if salida_horario or stop_activado or tope_alcanzado:
                exits[i] = True
                en_posicion = False
                entrada_precio = np.nan
                barras_en_posicion = 0

    entries = pd.Series(entries, index=idx)
    exits = pd.Series(exits, index=idx)

    return entries, exits