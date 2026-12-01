import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (10, 30, "int"),
    "d_umbral": (0.2, 2.0, "float"),
    "s_stop": (0.5, 3.0, "float"),
    "hora_pre_hueco": (10, 16, "int"),
}


def _atr(df, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()
    return atr


def indicators(df, atr_period, d_umbral, s_stop, hora_pre_hueco):
    atr = _atr(df, atr_period)

    hour = df.index.hour
    es_hora_pre_hueco = pd.Series(hour == hora_pre_hueco, index=df.index)

    # Retorno del tramo diurno previo: desde la apertura de la sesión (primera
    # barra del día) hasta el cierre de la barra actual, usando solo datos
    # pasados/actuales (no futuros).
    day_key = pd.Series(df.index.date, index=df.index)
    open_dia = df["open"].groupby(day_key).transform("first")
    retorno_diurno = df["close"] - open_dia

    atr_valido = atr.replace(0, np.nan)
    retorno_normalizado = retorno_diurno / atr_valido

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["retorno_diurno"] = retorno_diurno
    out["retorno_normalizado"] = retorno_normalizado
    out["es_hora_pre_hueco"] = es_hora_pre_hueco.astype(float)
    out["umbral_entrada"] = -d_umbral
    return out


def generate_signals(df, atr_period, d_umbral, s_stop, hora_pre_hueco):
    ind = indicators(df, atr_period, d_umbral, s_stop, hora_pre_hueco)

    hour = df.index.hour
    day_key = pd.Series(df.index.date, index=df.index)

    condicion_venta_diurna = ind["retorno_normalizado"] < -d_umbral
    es_pre_hueco = ind["es_hora_pre_hueco"] > 0.5

    entries = (es_pre_hueco & condicion_venta_diurna).fillna(False)

    # Salida por tiempo: primera barra de reapertura de cada día, es decir la
    # primera barra cuya hora sea distinta (y posterior en el ciclo) a la de
    # pre-hueco dentro de la secuencia de barras. La detectamos como la
    # primera barra del "día operativo siguiente" tras una entrada, usando el
    # hecho de que tras la hora de pre-hueco cambia el bloque horario.
    es_primera_barra_dia = pd.Series(day_key.values != day_key.shift(1).values, index=df.index)
    es_primera_barra_dia.iloc[0] = True

    en_posicion = False
    exits = pd.Series(False, index=df.index)
    precio_entrada = np.nan
    atr_entrada = np.nan

    close = df["close"].values
    atr_vals = ind["atr"].values
    entries_vals = entries.values
    primera_barra_vals = es_primera_barra_dia.values

    salida_stop = np.zeros(len(df), dtype=bool)
    salida_tiempo = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if en_posicion:
            # Salida por tiempo: primera barra de reapertura (primera barra
            # del nuevo día operativo)
            if primera_barra_vals[i]:
                salida_tiempo[i] = True
                en_posicion = False
                continue
            # Salida por stop: caída > S * ATR desde la entrada
            if not np.isnan(atr_entrada) and not np.isnan(precio_entrada):
                if (precio_entrada - close[i]) > s_stop * atr_entrada:
                    salida_stop[i] = True
                    en_posicion = False
                    continue

        if not en_posicion and entries_vals[i]:
            en_posicion = True
            precio_entrada = close[i]
            atr_entrada = atr_vals[i]

    exits = pd.Series(salida_stop | salida_tiempo, index=df.index)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits