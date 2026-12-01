import pandas as pd
import numpy as np

PARAM_SPACE = {
    "barras_caida": (2, 10, "int"),
    "k_sigma": (1.0, 4.5, "float"),
    "vol_window": (20, 250, "int"),
    "hold_max": (2, 40, "int"),
}


def indicators(df_a, df_b, barras_caida, k_sigma, vol_window, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_act = close_a.pct_change(barras_caida)
    ret_ref = close_b.pct_change(barras_caida)
    exceso = ret_act - ret_ref

    # Solo información ya cerrada: desplazamos una barra antes de comparar
    ret_act_c = ret_act.shift(1)
    exceso_c = exceso.shift(1)

    vol_exceso = exceso_c.rolling(vol_window).std()

    umbral = -k_sigma * vol_exceso

    out = pd.DataFrame(index=df_a.index)
    out["ret_act"] = ret_act
    out["ret_ref"] = ret_ref
    out["exceso"] = exceso
    out["ret_act_c"] = ret_act_c
    out["exceso_c"] = exceso_c
    out["vol_exceso"] = vol_exceso
    out["umbral"] = umbral
    return out


def generate_signals(df_a, df_b, barras_caida, k_sigma, vol_window, hold_max):
    ind = indicators(df_a, df_b, barras_caida, k_sigma, vol_window, hold_max)

    exceso_c = ind["exceso_c"]
    ret_act_c = ind["ret_act_c"]
    umbral = ind["umbral"]

    condicion_entrada = (exceso_c < umbral) & (ret_act_c < 0)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)

    en_posicion = False
    barras_en_posicion = 0

    cond_valores = condicion_entrada.to_numpy()
    exceso_valores = ind["exceso"].to_numpy()
    exceso_c_valores = exceso_c.to_numpy()

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            # Salida: el exceso (ya cerrado, de la barra anterior) cruza por
            # encima de 0, o se cumplió el máximo de barras en posición.
            cierre_descuento = (not np.isnan(exceso_c_valores[i])) and exceso_c_valores[i] >= 0
            if cierre_descuento or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if cond_valores[i]:
                entradas_largo.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0

    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto