import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "disp_tol": (1.1, 2.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, z_salida, disp_tol, hold_max):
    # df_a = gbpusd, df_b = eurusd
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()
    desv_segura = desv.replace(0.0, np.nan)
    z = (spread - media) / desv_segura

    ventana_disp = max(2, ventana // 2)
    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()
    disp_a = ret_a.rolling(ventana_disp, min_periods=ventana_disp).std()
    disp_b = ret_b.rolling(ventana_disp, min_periods=ventana_disp).std()
    disp_b_segura = disp_b.replace(0.0, np.nan)
    ratio_disp = disp_a / disp_b_segura

    filtro_cobertura = (ratio_disp <= disp_tol) & (ratio_disp >= (1.0 / disp_tol))
    filtro_cobertura = filtro_cobertura.fillna(False)

    banda_entrada_larga = media - umbral_z * desv_segura
    banda_entrada_corta = media + umbral_z * desv_segura
    banda_salida_sup = media + z_salida * desv_segura
    banda_salida_inf = media - z_salida * desv_segura

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["ratio_disp"] = ratio_disp
    out["filtro_cobertura"] = filtro_cobertura
    out["banda_entrada_larga"] = banda_entrada_larga
    out["banda_entrada_corta"] = banda_entrada_corta
    out["banda_salida_sup"] = banda_salida_sup
    out["banda_salida_inf"] = banda_salida_inf
    out["hold_max"] = float(hold_max)

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, disp_tol, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_salida, disp_tol, hold_max)

    idx = df_a.index
    n = len(idx)

    z_list = ind["z"].tolist()
    filtro_list = ind["filtro_cobertura"].tolist()

    entradas_largo = [False] * n
    salidas_largo = [False] * n
    entradas_corto = [False] * n
    salidas_corto = [False] * n

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_list[i]
        fi = bool(filtro_list[i])
        zi_valido = zi is not None and not (isinstance(zi, float) and np.isnan(zi))

        if posicion == 0:
            if zi_valido and fi:
                if zi < -umbral_z:
                    entradas_largo[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > umbral_z:
                    entradas_corto[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            z_ok_salida = zi_valido and abs(zi) < z_salida
            tiempo_agotado = barras_en_pos >= hold_max
            if z_ok_salida or tiempo_agotado:
                if posicion == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, dtype=bool)
    salidas_largo = pd.Series(salidas_largo, index=idx, dtype=bool)
    entradas_corto = pd.Series(entradas_corto, index=idx, dtype=bool)
    salidas_corto = pd.Series(salidas_corto, index=idx, dtype=bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto