import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_evento": (9.0, 19.0, "float"),
    "umbral_evento": (0.05, 0.6, "float"),
    "k_volumen": (1.0, 3.0, "float"),
    "lookback_sesiones": (10, 30, "int"),
    "H_barras": (3, 12, "int"),
}


def indicators(df, hora_evento, umbral_evento, k_volumen, lookback_sesiones, H_barras):
    idx = df.index

    # Hora del dia en formato decimal (p.ej. 14.5 = 14:30) para localizar
    # la barra de 30min que contiene la publicacion semanal de inventarios.
    hour_frac = pd.Series(idx.hour + idx.minute / 60.0, index=idx)

    # Identificador del "time-of-day" (hhmm) para comparar cada barra solo
    # contra barras de la misma hora en sesiones anteriores.
    tod = pd.Series(idx.hour * 100 + idx.minute, index=idx)

    retorno_barra = (df["close"] - df["open"]) / df["open"]

    # Mediana de volumen de tics de las barras de la misma hora en las
    # 'lookback_sesiones' sesiones previas. shift(1) antes del rolling
    # excluye la barra actual: solo se usa informacion pasada.
    vol_mediana = df["volume"].groupby(tod).transform(
        lambda s: s.shift(1).rolling(lookback_sesiones, min_periods=lookback_sesiones).median()
    )

    ratio_volumen = df["volume"] / vol_mediana

    es_miercoles = pd.Series(idx.dayofweek == 2, index=idx)
    es_barra_evento = es_miercoles & (hour_frac <= hora_evento) & ((hour_frac + 0.5) > hora_evento)

    out = pd.DataFrame(index=idx)
    out["retorno_barra"] = retorno_barra
    out["vol_mediana"] = vol_mediana
    out["ratio_volumen"] = ratio_volumen
    out["hour_frac"] = hour_frac
    out["es_barra_evento"] = es_barra_evento.astype(float)
    return out


def generate_signals(df, hora_evento, umbral_evento, k_volumen, lookback_sesiones, H_barras):
    ind = indicators(df, hora_evento, umbral_evento, k_volumen, lookback_sesiones, H_barras)

    idx = df.index
    n = len(df)

    es_barra_evento = ind["es_barra_evento"].to_numpy(dtype=bool)
    retorno = ind["retorno_barra"].to_numpy()
    ratio_vol = ind["ratio_volumen"].to_numpy()
    umbral = umbral_evento / 100.0

    # Barra de evento "valida": miercoles, cae en la ventana horaria del
    # informe, con retorno alcista por encima del umbral y expansion de
    # volumen de tics frente a la mediana historica a la misma hora.
    evento_valido = np.zeros(n, dtype=bool)
    for i in range(n):
        if es_barra_evento[i] and not np.isnan(retorno[i]) and not np.isnan(ratio_vol[i]):
            if retorno[i] > umbral and ratio_vol[i] > k_volumen:
                evento_valido[i] = True

    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    dates = idx.date

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    stop_low = None
    entry_date = None
    bars_held = 0

    for i in range(n):
        if en_posicion:
            bars_held += 1
            salida = False

            # Stop: el precio perfora el minimo de la barra del evento.
            if lows[i] < stop_low:
                salida = True
            # Salida por tiempo: H barras de 30min desde la entrada.
            elif bars_held >= H_barras:
                salida = True
            # Cierre forzoso al terminar la sesion del mismo miercoles.
            elif dates[i] != entry_date:
                salida = True

            if salida:
                exits_arr[i] = True
                en_posicion = False
                stop_low = None
                entry_date = None
                bars_held = 0
            continue

        # Entrada en la barra inmediatamente posterior a la barra del
        # evento (la barra del evento ya esta cerrada, sin lookahead).
        if i > 0 and evento_valido[i - 1]:
            entries_arr[i] = True
            en_posicion = True
            stop_low = lows[i - 1]
            entry_date = dates[i - 1]
            bars_held = 0

    # Si quedo una posicion abierta al final de los datos, se cierra en
    # la ultima barra disponible.
    if en_posicion:
        exits_arr[n - 1] = True

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)
    return entries, exits