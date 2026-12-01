import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (60, 300, "int"),
    "n_corto": (10, 60, "int"),
    "k_banda": (1.0, 3.5, "float"),
    "hold_max": (10, 90, "int"),
}


def indicators(df_a, df_b, n_largo, n_corto, k_banda, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    s = log_a - log_b
    m_largo = s.rolling(window=n_largo, min_periods=n_largo).mean()
    d = s - m_largo
    desv_corta = d.rolling(window=n_corto, min_periods=n_corto).std()
    banda = k_banda * desv_corta

    hist_suficiente = (s.expanding().count() >= n_largo)

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["m_largo"] = m_largo
    out["d"] = d
    out["desv_corta"] = desv_corta
    out["banda"] = banda
    out["hist_suficiente"] = hist_suficiente
    return out


def generate_signals(df_a, df_b, n_largo, n_corto, k_banda, hold_max):
    ind = indicators(df_a, df_b, n_largo, n_corto, k_banda, hold_max)

    d = ind["d"]
    banda = ind["banda"]
    hist_ok = ind["hist_suficiente"]

    valido = hist_ok & d.notna() & banda.notna()

    d_prev = d.shift(1)

    spread_barato = valido & (d < -banda)
    spread_caro = valido & (d > banda)

    cruza_cero_desde_abajo = valido & d_prev.notna() & (d_prev < 0) & (d >= 0)
    cruza_cero_desde_arriba = valido & d_prev.notna() & (d_prev > 0) & (d <= 0)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    idx = df_a.index
    sb = spread_barato.values
    sc = spread_caro.values
    cero_ab = cruza_cero_desde_abajo.values
    cero_ar = cruza_cero_desde_arriba.values

    for i in range(n):
        salida_l = False
        salida_c = False

        if en_largo:
            barras_en_pos += 1
            if cero_ab[i] or barras_en_pos >= hold_max:
                salida_l = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if cero_ar[i] or barras_en_pos >= hold_max:
                salida_c = True
                en_corto = False
                barras_en_pos = 0

        entrada_l = False
        entrada_c = False

        if not en_largo and not en_corto:
            if sb[i]:
                entrada_l = True
                en_largo = True
                barras_en_pos = 0
            elif sc[i]:
                entrada_c = True
                en_corto = True
                barras_en_pos = 0

        entradas_largo.iloc[i] = entrada_l
        salidas_largo.iloc[i] = salida_l
        entradas_corto.iloc[i] = entrada_c
        salidas_corto.iloc[i] = salida_c

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto