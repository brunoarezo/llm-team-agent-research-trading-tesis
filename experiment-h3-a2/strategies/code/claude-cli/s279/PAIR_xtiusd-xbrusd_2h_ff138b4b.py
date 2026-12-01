import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (150, 500, "int"),
    "z_in": (1.5, 4.0, "float"),
    "z_out": (0.2, 1.5, "float"),
    "hold_max": (20, 200, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, hold_max):
    r = df_a["close"] / df_b["close"]
    media = r.rolling(ventana, min_periods=ventana).mean()
    desv = r.rolling(ventana, min_periods=ventana).std()
    z = (r - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["z_prev"] = z.shift(1)
    out["z_prev2"] = z.shift(2)
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, hold_max)
    z = ind["z"]
    z_prev = ind["z_prev"]
    z_prev2 = ind["z_prev2"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valid = z.notna() & z_prev.notna() & z_prev2.notna()

    # Giro confirmado ya cerrado antes de entrar:
    # spread barato (z muy negativo) y ya en recuperación: z_prev > z_prev2
    giro_alcista = (z_prev > z_prev2)
    # spread caro (z muy positivo) y ya en corrección: z_prev < z_prev2
    giro_bajista = (z_prev < z_prev2)

    cond_largo = valid & (z < -z_in) & giro_alcista
    cond_corto = valid & (z > z_in) & giro_bajista

    # Aseguramos exclusividad mutua (por si ambos umbrales se cruzasen en el mismo z, imposible aquí pero se refuerza)
    entradas_largo = cond_largo & ~cond_corto
    entradas_corto = cond_corto & ~cond_largo

    salidas_largo = valid & (z > -z_out)
    salidas_corto = valid & (z < z_out)

    # hold_max: forzar salida tras N barras desde la última entrada, simulando estado secuencial
    pos_state = 0  # 0 = plano, 1 = largo, -1 = corto
    barras_en_pos = 0
    sal_largo_arr = salidas_largo.values.copy()
    sal_corto_arr = salidas_corto.values.copy()
    ent_largo_arr = entradas_largo.values.copy()
    ent_corto_arr = entradas_corto.values.copy()

    for i in range(n):
        if pos_state == 0:
            if ent_largo_arr[i]:
                pos_state = 1
                barras_en_pos = 0
            elif ent_corto_arr[i]:
                pos_state = -1
                barras_en_pos = 0
        elif pos_state == 1:
            barras_en_pos += 1
            ent_largo_arr[i] = False
            ent_corto_arr[i] = False
            if sal_largo_arr[i] or barras_en_pos >= hold_max:
                sal_largo_arr[i] = True
                pos_state = 0
                barras_en_pos = 0
            else:
                sal_largo_arr[i] = False
        elif pos_state == -1:
            barras_en_pos += 1
            ent_largo_arr[i] = False
            ent_corto_arr[i] = False
            if sal_corto_arr[i] or barras_en_pos >= hold_max:
                sal_corto_arr[i] = True
                pos_state = 0
                barras_en_pos = 0
            else:
                sal_corto_arr[i] = False

    entradas_largo = pd.Series(ent_largo_arr, index=df_a.index)
    entradas_corto = pd.Series(ent_corto_arr, index=df_a.index)
    salidas_largo = pd.Series(sal_largo_arr, index=df_a.index) & (~entradas_largo)
    salidas_corto = pd.Series(sal_corto_arr, index=df_a.index) & (~entradas_corto)

    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)
    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto