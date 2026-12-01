import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 80, "int"),
    "mult_dislocacion": (1.1, 3.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, z_salida, hold_max, mult_dislocacion):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desviacion.replace(0, np.nan)

    # ATR(14) simple (rango verdadero) para cada pata, usando solo datos pasados/presentes
    def atr(df, periodo=14):
        high = df["high"]
        low = df["low"]
        close_prev = df["close"].shift(1)
        tr1 = high - low
        tr2 = (high - close_prev).abs()
        tr3 = (low - close_prev).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(periodo, min_periods=periodo).mean()

    atr_a = atr(df_a, 14)
    atr_b = atr(df_b, 14)

    rango_a = (df_a["high"] - df_a["low"])
    rango_b = (df_b["high"] - df_b["low"])

    ratio_a = rango_a / atr_a.replace(0, np.nan)
    ratio_b = rango_b / atr_b.replace(0, np.nan)

    # condicion de atribucion: el desplazamiento nace en la pata plata (B)
    dislocacion_plata = ratio_b > (mult_dislocacion * ratio_a)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["atr_a"] = atr_a
    out["atr_b"] = atr_b
    out["ratio_a"] = ratio_a
    out["ratio_b"] = ratio_b
    out["dislocacion_plata"] = dislocacion_plata

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, hold_max, mult_dislocacion):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_salida, hold_max, mult_dislocacion)
    z = ind["z"]
    dislocacion = ind["dislocacion_plata"].fillna(False)

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_prev = z.shift(1)

    cruce_bajista = (z < -umbral_z) & (z_prev >= -umbral_z)
    cruce_alcista = (z > umbral_z) & (z_prev <= umbral_z)

    cond_entrada_largo = cruce_bajista & dislocacion
    cond_entrada_corto = cruce_alcista & dislocacion

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.to_numpy()
    entrar_largo_vals = cond_entrada_largo.to_numpy()
    entrar_corto_vals = cond_entrada_corto.to_numpy()

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        valido = not math.isnan(zi) if zi is not None else False

        if posicion == 1:
            barras_en_posicion += 1
            salir = False
            if valido and abs(zi) < z_salida:
                salir = True
            elif barras_en_posicion >= hold_max:
                salir = True
            if salir:
                sl[i] = True
                posicion = 0
                barras_en_posicion = 0
            continue

        if posicion == -1:
            barras_en_posicion += 1
            salir = False
            if valido and abs(zi) < z_salida:
                salir = True
            elif barras_en_posicion >= hold_max:
                salir = True
            if salir:
                sc[i] = True
                posicion = 0
                barras_en_posicion = 0
            continue

        # posicion == 0: plano, buscar entrada
        if entrar_largo_vals[i]:
            el[i] = True
            posicion = 1
            barras_en_posicion = 0
        elif entrar_corto_vals[i]:
            ec[i] = True
            posicion = -1
            barras_en_posicion = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto