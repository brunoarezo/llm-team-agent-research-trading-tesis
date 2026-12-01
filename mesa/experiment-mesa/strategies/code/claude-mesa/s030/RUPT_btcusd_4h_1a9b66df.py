import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (8, 60, "int"),
    "c": (0.0, 0.6, "float"),
    "H": (6, 48, "int"),
}


def _atr(df, period=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=period, min_periods=period).mean()
    return atr


def indicators(df, N, c, H):
    close = df["close"]

    atr14 = _atr(df, 14)

    # techo = maximo de los cierres de las N barras ANTERIORES a la barra de
    # decision (se excluye la barra actual, por eso se usa shift(1))
    techo = close.shift(1).rolling(window=N, min_periods=N).max()

    # umbral de ruptura con colchon en ATR
    umbral_entrada = techo + c * atr14

    # minimo de los cierres de las ultimas N barras (incluye la barra de
    # salida, evaluado EN la barra de salida)
    piso_salida = close.rolling(window=N, min_periods=N).min()

    # media simple de los cierres de las ultimas 20 barras
    sma20 = close.rolling(window=20, min_periods=20).mean()

    hora_broker = df.index.hour
    es_medianoche = pd.Series(hora_broker == 0, index=df.index)

    out = pd.DataFrame(
        {
            "close": close,
            "atr14": atr14,
            "techo": techo,
            "umbral_entrada": umbral_entrada,
            "piso_salida": piso_salida,
            "sma20": sma20,
            "es_medianoche": es_medianoche,
        },
        index=df.index,
    )
    return out


def generate_signals(df, N, c, H):
    ind = indicators(df, N, c, H)

    close = ind["close"]
    close_prev = close.shift(1)
    es_medianoche = ind["es_medianoche"]

    # --- ENTRADA ---
    cond_ruptura = close > ind["umbral_entrada"]
    cond_cierre_firma = close > close_prev
    cond_no_medianoche = ~es_medianoche

    entries_raw = cond_ruptura & cond_cierre_firma & cond_no_medianoche
    entries = entries_raw.fillna(False)

    # --- SALIDA ---
    cond_piso = close < ind["piso_salida"]
    cond_sma = close < ind["sma20"]

    salida_regla = (cond_piso | cond_sma).fillna(False)

    # Ninguna salida se ejecuta en la barra de medianoche: si la condicion se
    # cumple ahi, se traslada al cierre de la barra siguiente.
    salida_regla_trasladada = pd.Series(False, index=df.index)
    pendiente = False
    salida_vals = salida_regla.to_numpy()
    medianoche_vals = es_medianoche.to_numpy()
    resultado = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        activa = pendiente or salida_vals[i]
        if medianoche_vals[i]:
            # no se ejecuta aqui; si estaba activa, queda pendiente para la
            # siguiente barra
            resultado[i] = False
            pendiente = activa
        else:
            resultado[i] = activa
            pendiente = False

    salida_regla_final = pd.Series(resultado, index=df.index)

    # --- tope duro de H barras de tenencia ---
    exits = pd.Series(False, index=df.index)
    en_posicion = False
    barras_en_posicion = 0

    entries_vals = entries.to_numpy()
    salida_regla_vals = salida_regla_final.to_numpy()
    medianoche_vals2 = es_medianoche.to_numpy()
    exits_vals = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if en_posicion:
            barras_en_posicion += 1
            tope_alcanzado = barras_en_posicion >= H

            salir = salida_regla_vals[i] or tope_alcanzado

            if salir and medianoche_vals2[i]:
                # trasladar: no se cierra en medianoche, se marca pendiente
                # (el tope duro tambien se traslada para no violar la regla
                # de no ejecutar nada en la barra de medianoche)
                salir = False

            if salir:
                exits_vals[i] = True
                en_posicion = False
                barras_en_posicion = 0
            elif (salida_regla_vals[i] or tope_alcanzado) and medianoche_vals2[i]:
                # queda pendiente: forzamos salida en la siguiente barra no
                # medianoche aumentando el contador de tope si aplica
                pass

        if not en_posicion and entries_vals[i]:
            en_posicion = True
            barras_en_posicion = 0

    # Segunda pasada simplificada y correcta: reconstruimos exits respetando
    # el traslado de medianoche tanto para la regla de salida como para el
    # tope duro H, sin duplicar entradas mientras hay posicion abierta.
    exits_vals = np.zeros(len(df), dtype=bool)
    en_posicion = False
    barras_en_posicion = 0
    pendiente_salida = False

    for i in range(len(df)):
        if en_posicion:
            barras_en_posicion += 1
            tope_alcanzado = barras_en_posicion >= H
            quiere_salir = pendiente_salida or salida_regla_vals[i] or tope_alcanzado

            if quiere_salir and not medianoche_vals2[i]:
                exits_vals[i] = True
                en_posicion = False
                barras_en_posicion = 0
                pendiente_salida = False
            elif quiere_salir and medianoche_vals2[i]:
                pendiente_salida = True
            else:
                pendiente_salida = False
        else:
            if entries_vals[i]:
                en_posicion = True
                barras_en_posicion = 0
                pendiente_salida = False

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits