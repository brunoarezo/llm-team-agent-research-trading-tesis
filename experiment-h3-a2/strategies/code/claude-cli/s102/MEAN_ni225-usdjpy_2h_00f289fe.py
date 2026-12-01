import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_n": (3, 20, "int"),
    "k": (0.5, 3.0, "float"),
    "vol_win": (100, 400, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, drop_n, k, vol_win, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a_n = close_a.pct_change(drop_n)
    ret_b_n = close_b.pct_change(drop_n)

    ret_a_1 = close_a.pct_change(1)
    roll_std_a = ret_a_1.rolling(vol_win).std()

    umbral_caida = -k * roll_std_a * np.sqrt(drop_n)

    caida_anormal = ret_a_n < umbral_caida
    yen_apreciado = ret_b_n < 0.0

    nivel_objetivo = close_a.shift(drop_n)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a_n"] = ret_a_n
    out["ret_b_n"] = ret_b_n
    out["roll_std_a"] = roll_std_a
    out["umbral_caida"] = umbral_caida
    out["caida_anormal"] = caida_anormal
    out["yen_apreciado"] = yen_apreciado
    out["nivel_objetivo"] = nivel_objetivo
    return out


def generate_signals(df_a, df_b, drop_n, k, vol_win, hold_max):
    ind = indicators(df_a, df_b, drop_n, k, vol_win, hold_max)
    close_a = df_a["close"]
    n = len(df_a)

    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    señal_entrada = (ind["caida_anormal"] & ind["yen_apreciado"]).fillna(False)

    en_posicion = False
    barras_en_pos = 0
    idx_entrada = -1

    valid = ~(ind["ret_a_n"].isna() | ind["ret_b_n"].isna() | ind["umbral_caida"].isna() | ind["nivel_objetivo"].isna())

    for i in range(n):
        if not en_posicion:
            if valid.iloc[i] and señal_entrada.iloc[i]:
                entradas_largo.iloc[i] = True
                en_posicion = True
                barras_en_pos = 0
                idx_entrada = i
        else:
            barras_en_pos += 1
            nivel_objetivo_entrada = ind["nivel_objetivo"].iloc[idx_entrada]
            recuperado = close_a.iloc[i] >= nivel_objetivo_entrada
            agotado = barras_en_pos >= hold_max
            if recuperado or agotado:
                salidas_largo.iloc[i] = True
                en_posicion = False

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto