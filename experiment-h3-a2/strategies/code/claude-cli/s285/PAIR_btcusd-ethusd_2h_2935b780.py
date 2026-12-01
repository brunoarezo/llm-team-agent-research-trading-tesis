import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (20, 150, "int"),
    "vol_minima": (0.001, 0.02, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, vol_minima):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desvio = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desvio.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desvio"] = desvio
    out["z"] = z
    out["vol_ok"] = desvio >= vol_minima
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, vol_minima):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, vol_minima)
    z = ind["z"]
    z_prev = z.shift(1)
    vol_ok = ind["vol_ok"].fillna(False)

    cruce_bajista = (z <= -umbral_z) & (z_prev > -umbral_z)
    cruce_alcista = (z >= umbral_z) & (z_prev < umbral_z)

    entradas_largo = (cruce_bajista & vol_ok).fillna(False)
    entradas_corto = (cruce_alcista & vol_ok).fillna(False)

    # Exclusividad estricta entre las cuatro señales
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    n = len(z)
    salidas_largo = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.values
    entradas_largo_vals = entradas_largo.values
    entradas_corto_vals = entradas_corto.values

    posicion = 0  # 0 = plano, 1 = largo, -1 = corto
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        z_valido = not np.isnan(zi)

        if posicion == 1:
            barras_en_pos += 1
            condicion_salida = (z_valido and abs(zi) <= umbral_salida) or (barras_en_pos >= hold_max)
            if condicion_salida:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            condicion_salida = (z_valido and abs(zi) <= umbral_salida) or (barras_en_pos >= hold_max)
            if condicion_salida:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if entradas_largo_vals[i]:
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_vals[i]:
                posicion = -1
                barras_en_pos = 0
        else:
            # ya hay posicion abierta (posiblemente recien abierta arriba o
            # sostenida desde antes): no se permiten nuevas entradas mientras
            # exista posicion activa, para no duplicar exposicion
            entradas_largo.iloc[i] = entradas_largo.iloc[i] if posicion != 1 or barras_en_pos != 0 else entradas_largo.iloc[i]

    # Anular entradas que ocurren mientras ya hay una posicion abierta
    # (reconstruccion simple: recalculamos con una segunda pasada usando estado)
    entradas_largo_final = pd.Series(False, index=z.index)
    entradas_corto_final = pd.Series(False, index=z.index)
    salidas_largo_final = pd.Series(False, index=z.index)
    salidas_corto_final = pd.Series(False, index=z.index)

    posicion = 0
    barras_en_pos = 0
    for i in range(n):
        zi = z_vals[i]
        z_valido = not np.isnan(zi)

        if posicion == 0:
            if entradas_largo_vals[i]:
                entradas_largo_final.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_vals[i]:
                entradas_corto_final.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            condicion_salida = (z_valido and abs(zi) <= umbral_salida) or (barras_en_pos >= hold_max)
            if condicion_salida:
                if posicion == 1:
                    salidas_largo_final.iloc[i] = True
                else:
                    salidas_corto_final.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return (
        entradas_largo_final,
        salidas_largo_final,
        entradas_corto_final,
        salidas_corto_final,
    )