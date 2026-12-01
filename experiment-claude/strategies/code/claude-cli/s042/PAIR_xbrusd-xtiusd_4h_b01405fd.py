import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (60, 400, "int"),
    "umbral_entrada": (1.2, 4.0, "float"),
    "umbral_stop": (3.0, 8.0, "float"),
    "k_giro": (2, 10, "int"),
}


def _true_range_spread(spread):
    prev = spread.shift(1)
    tr = (spread - prev).abs()
    tr.iloc[0] = np.nan
    return tr


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_stop, k_giro):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)
    media_larga = s.rolling(ventana, min_periods=ventana).mean()
    d = s - media_larga

    tr = _true_range_spread(s)
    atr_spread = tr.rolling(ventana, min_periods=ventana).mean()

    r = d / atr_spread

    minimo_k = s.rolling(k_giro, min_periods=k_giro).min()
    maximo_k = s.rolling(k_giro, min_periods=k_giro).max()

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["media_larga"] = media_larga
    out["desviacion"] = d
    out["atr_spread"] = atr_spread
    out["r"] = r
    out["minimo_k"] = minimo_k
    out["maximo_k"] = maximo_k
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_stop, k_giro):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_stop, k_giro)

    r = ind["r"]
    s = ind["spread"]
    minimo_k = ind["minimo_k"]
    maximo_k = ind["maximo_k"]

    r_prev = r.shift(1)
    s_prev = s.shift(1)
    minimo_k_prev = minimo_k.shift(1)
    maximo_k_prev = maximo_k.shift(1)

    valid = r.notna() & r_prev.notna() & s_prev.notna() & minimo_k_prev.notna() & maximo_k_prev.notna()

    # Spread barato: r muy negativo pero ya dejó de ampliarse (la barra
    # anterior cerró por encima del mínimo de las últimas k barras previas).
    dejo_de_caer = s_prev > minimo_k_prev
    entradas_largo = valid & (r < -umbral_entrada) & dejo_de_caer

    # Spread caro: r muy positivo pero ya dejó de ampliarse hacia arriba.
    dejo_de_subir = s_prev < maximo_k_prev
    entradas_corto = valid & (r > umbral_entrada) & dejo_de_subir

    # Salidas: retorno a la media larga (cruce de cero) o ruptura estructural (|r| > umbral_stop)
    cruce_a_cero_desde_abajo = valid & (r_prev < 0) & (r >= 0)
    cruce_a_cero_desde_arriba = valid & (r_prev > 0) & (r <= 0)

    stop_largo = valid & (r < -umbral_stop)
    stop_corto = valid & (r > umbral_stop)

    salidas_largo = cruce_a_cero_desde_abajo | stop_largo
    salidas_corto = cruce_a_cero_desde_arriba | stop_corto

    # Garantizar exclusividad entre entrada largo y entrada corto (no pueden solaparse por construcción,
    # pero se fuerza por seguridad)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto