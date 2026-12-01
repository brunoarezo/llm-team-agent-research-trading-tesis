import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, z_n, z_entrada, z_salida, z_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=z_n, min_periods=z_n).mean()
    desv = spread.rolling(window=z_n, min_periods=z_n).std()

    z = (spread - media) / desv

    # Percentil 20 de la desviación típica sobre las últimas 500 barras
    # (solo información pasada, min_periods para evitar look-ahead)
    desv_p20 = desv.rolling(window=500, min_periods=z_n).quantile(0.20)
    filtro_vol = desv > desv_p20

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_p20"] = desv_p20
    out["filtro_vol"] = filtro_vol

    return out


def generate_signals(df_a, df_b, z_n, z_entrada, z_salida, z_stop, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entrada, z_salida, z_stop, hold_max)
    z = ind["z"]
    filtro_vol = ind["filtro_vol"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valido = z.notna() & filtro_vol.notna()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    filtro_vals = filtro_vol.values
    valido_vals = valido.values

    for i in range(n):
        if not valido_vals[i]:
            # Sin datos suficientes: no se puede evaluar entrada; si hay
            # posición abierta se mantiene sin tocarla (no forzamos cierre
            # por falta de dato, solo por reglas de salida normales).
            continue

        zi = z_vals[i]
        vol_ok = filtro_vals[i]

        if posicion == 0:
            if vol_ok and zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif vol_ok and zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            if posicion == 1:
                salir = (abs(zi) < z_salida) or (barras_en_pos >= hold_max) or (zi < -z_stop)
                if salir:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
            else:  # posicion == -1
                salir = (abs(zi) < z_salida) or (barras_en_pos >= hold_max) or (zi > z_stop)
                if salir:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto