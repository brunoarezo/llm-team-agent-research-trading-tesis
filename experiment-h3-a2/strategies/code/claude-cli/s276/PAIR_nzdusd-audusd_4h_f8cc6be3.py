import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (60, 300, "int"),
    "umbral_entrada": (1.2, 3.5, "float"),
    "umbral_salida": (0.2, 1.5, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (ratio - media) / desv
    z_prev = z.shift(1)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["z_prev"] = z_prev
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["z"]
    z_prev = ind["z_prev"]

    valid = z.notna() & z_prev.notna()

    # Dislocación grande a la baja del ratio nzdusd/audusd (NZD barato frente a AUD)
    # y la dislocación ya dejó de ampliarse (z[t] >= z[t-1]).
    cond_entrada_largo = valid & (z < -umbral_entrada) & (z >= z_prev)

    # Dislocación grande al alza del ratio (NZD caro frente a AUD), simétrica,
    # con la ampliación ya frenada (z[t] <= z[t-1]).
    cond_entrada_corto = valid & (z > umbral_entrada) & (z <= z_prev)

    cond_salida_largo = valid & (z >= -umbral_salida)
    cond_salida_corto = valid & (z <= umbral_salida)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    idx = df_a.index
    el = cond_entrada_largo.values
    ec = cond_entrada_corto.values
    sl = cond_salida_largo.values
    sc = cond_salida_corto.values

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        if posicion == 0:
            if el[i]:
                posicion = 1
                barras_en_pos = 0
                ent_l[i] = True
            elif ec[i]:
                posicion = -1
                barras_en_pos = 0
                ent_c[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if sl[i] or barras_en_pos >= hold_max:
                posicion = 0
                barras_en_pos = 0
                sal_l[i] = True
        elif posicion == -1:
            barras_en_pos += 1
            if sc[i] or barras_en_pos >= hold_max:
                posicion = 0
                barras_en_pos = 0
                sal_c[i] = True

    entradas_largo = pd.Series(ent_l, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto