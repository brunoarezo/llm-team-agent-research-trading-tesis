import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (40, 400, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "cruce_n": (5, 60, "int"),
    "hold_max": (20, 300, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, cruce_n, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)

    media = r.rolling(ventana, min_periods=ventana).mean()
    desv = r.rolling(ventana, min_periods=ventana).std(ddof=0)

    z = (r - media) / desv.replace(0.0, np.nan)

    signo = np.sign(r - media)
    signo_prev = signo.shift(1)
    cruce_evento = (signo != signo_prev) & signo_prev.notna() & (signo != 0)
    barras_desde_cruce = pd.Series(np.nan, index=r.index)

    contador = np.inf
    valores = []
    for evento in cruce_evento:
        if evento:
            contador = 0
        else:
            contador = contador + 1
        valores.append(contador)
    barras_desde_cruce = pd.Series(valores, index=r.index)

    oscilando = barras_desde_cruce <= cruce_n

    out = pd.DataFrame(index=r.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["barras_desde_cruce"] = barras_desde_cruce
    out["oscilando"] = oscilando
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, cruce_n, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, cruce_n, hold_max)
    z = ind["z"]
    oscilando = ind["oscilando"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    osc_vals = oscilando.to_numpy()

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    entradas_largo_np = np.zeros(n, dtype=bool)
    salidas_largo_np = np.zeros(n, dtype=bool)
    entradas_corto_np = np.zeros(n, dtype=bool)
    salidas_corto_np = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        oi = osc_vals[i]

        if np.isnan(zi):
            if estado == 1:
                salidas_largo_np[i] = True
                estado = 0
                barras_en_pos = 0
            elif estado == -1:
                salidas_corto_np[i] = True
                estado = 0
                barras_en_pos = 0
            continue

        if estado == 0:
            if oi and zi < -z_entrada:
                entradas_largo_np[i] = True
                estado = 1
                barras_en_pos = 0
            elif oi and zi > z_entrada:
                entradas_corto_np[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                salidas_largo_np[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                salidas_corto_np[i] = True
                estado = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_np, index=idx)
    salidas_largo = pd.Series(salidas_largo_np, index=idx)
    entradas_corto = pd.Series(entradas_corto_np, index=idx)
    salidas_corto = pd.Series(salidas_corto_np, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto