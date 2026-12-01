import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_ancla": (40, 200, "int"),
    "n_imp": (3, 20, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "imp_min": (0.3, 2.5, "float"),
    "hold_max": (10, 80, "int"),
}


def _base(df_a, df_b, n_ancla, n_imp):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r_a = log_a.diff()
    r_n = log_b.diff()
    diff_r = r_a - r_n

    spread = log_a - log_b
    media = spread.rolling(n_ancla, min_periods=n_ancla).mean()
    desv = spread.rolling(n_ancla, min_periods=n_ancla).std()

    z = (spread - media) / desv

    imp_sum = diff_r.rolling(n_imp, min_periods=n_imp).sum()
    std_diff_r = diff_r.rolling(n_ancla, min_periods=n_ancla).std()
    imp = imp_sum.abs() / std_diff_r

    horas = pd.Series(spread.index.hour, index=spread.index)
    en_horario = (horas >= 6) & (horas <= 20)

    return spread, media, desv, z, imp, en_horario


def indicators(df_a, df_b, n_ancla, n_imp, z_entrada, imp_min, hold_max):
    spread, media, desv, z, imp, en_horario = _base(df_a, df_b, n_ancla, n_imp)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["std_spread"] = desv
    out["z"] = z
    out["impulso"] = imp
    out["en_horario"] = en_horario
    return out


def generate_signals(df_a, df_b, n_ancla, n_imp, z_entrada, imp_min, hold_max):
    spread, media, desv, z, imp, en_horario = _base(df_a, df_b, n_ancla, n_imp)

    z_salida = z_entrada * 0.35
    z_stop = z_entrada + 1.5

    valido = z.notna() & imp.notna()

    filtro_impulso = imp >= imp_min

    entradas_largo = valido & en_horario & filtro_impulso & (z < -z_entrada)
    entradas_corto = valido & en_horario & filtro_impulso & (z > z_entrada)

    # Aseguramos exclusión mutua (por construcción ya lo son, pero se refuerza)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salidas_largo = valido & ((z > -z_salida) | (z < -z_stop))
    salidas_corto = valido & ((z < z_salida) | (z > z_stop))

    n = len(spread)
    idx = spread.index

    largo_final = pd.Series(False, index=idx)
    corto_final = pd.Series(False, index=idx)
    salida_largo_final = pd.Series(False, index=idx)
    salida_corto_final = pd.Series(False, index=idx)

    en_pos = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    ent_l = entradas_largo.to_numpy()
    ent_c = entradas_corto.to_numpy()
    sal_l = salidas_largo.to_numpy()
    sal_c = salidas_corto.to_numpy()

    largo_arr = np.zeros(n, dtype=bool)
    corto_arr = np.zeros(n, dtype=bool)
    sal_largo_arr = np.zeros(n, dtype=bool)
    sal_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_pos == 1:
            barras_en_pos += 1
            if sal_l[i] or barras_en_pos >= hold_max:
                sal_largo_arr[i] = True
                en_pos = 0
                barras_en_pos = 0
        elif en_pos == -1:
            barras_en_pos += 1
            if sal_c[i] or barras_en_pos >= hold_max:
                sal_corto_arr[i] = True
                en_pos = 0
                barras_en_pos = 0
        else:
            if ent_l[i]:
                largo_arr[i] = True
                en_pos = 1
                barras_en_pos = 0
            elif ent_c[i]:
                corto_arr[i] = True
                en_pos = -1
                barras_en_pos = 0

    entradas_largo_final = pd.Series(largo_arr, index=idx)
    salidas_largo_final = pd.Series(sal_largo_arr, index=idx)
    entradas_corto_final = pd.Series(corto_arr, index=idx)
    salidas_corto_final = pd.Series(sal_corto_arr, index=idx)

    return (
        entradas_largo_final,
        salidas_largo_final,
        entradas_corto_final,
        salidas_corto_final,
    )