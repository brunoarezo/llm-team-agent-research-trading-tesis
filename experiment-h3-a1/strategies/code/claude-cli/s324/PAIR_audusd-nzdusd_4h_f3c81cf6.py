import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lb": (10, 60, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 80, "int"),
}


def _diferencia_normalizada(df_a, df_b, n_lb):
    common_idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[common_idx]
    b = df_b.loc[common_idx]

    ret_a = a["close"] / a["close"].shift(n_lb) - 1.0
    ret_b = b["close"] / b["close"].shift(n_lb) - 1.0
    d = ret_a - ret_b

    tr_a = pd.concat([
        (a["high"] - a["low"]).abs(),
        (a["high"] - a["close"].shift(1)).abs(),
        (a["low"] - a["close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    tr_b = pd.concat([
        (b["high"] - b["low"]).abs(),
        (b["high"] - b["close"].shift(1)).abs(),
        (b["low"] - b["close"].shift(1)).abs(),
    ], axis=1).max(axis=1)

    rango_rel_a = (tr_a / a["close"].shift(1)).rolling(n_lb).mean()
    rango_rel_b = (tr_b / b["close"].shift(1)).rolling(n_lb).mean()
    rango_medio = (rango_rel_a + rango_rel_b) / 2.0

    d_norm = d / rango_medio.replace(0.0, np.nan)

    return common_idx, d, rango_medio, d_norm


def indicators(df_a, df_b, n_lb, z_entrada, z_salida, hold_max):
    common_idx, d, rango_medio, d_norm = _diferencia_normalizada(df_a, df_b, n_lb)

    out = pd.DataFrame(index=common_idx)
    out["diferencia_retornos"] = d
    out["rango_verdadero_medio"] = rango_medio
    out["diferencia_normalizada"] = d_norm
    out["nivel_entrada"] = z_entrada
    out["nivel_salida"] = z_salida

    return out


def generate_signals(df_a, df_b, n_lb, z_entrada, z_salida, hold_max):
    common_idx, d, rango_medio, d_norm = _diferencia_normalizada(df_a, df_b, n_lb)

    entradas_largo = (d_norm < -z_entrada).fillna(False)
    entradas_corto = (d_norm > z_entrada).fillna(False)

    salidas_largo = (d_norm >= -z_salida).fillna(False)
    salidas_corto = (d_norm <= z_salida).fillna(False)

    barras_en_pos_largo = 0
    barras_en_pos_corto = 0
    en_largo = False
    en_corto = False

    sal_largo_final = pd.Series(False, index=common_idx)
    sal_corto_final = pd.Series(False, index=common_idx)
    ent_largo_final = pd.Series(False, index=common_idx)
    ent_corto_final = pd.Series(False, index=common_idx)

    for i, idx in enumerate(common_idx):
        e_l = bool(entradas_largo.iloc[i])
        e_c = bool(entradas_corto.iloc[i])
        s_l = bool(salidas_largo.iloc[i])
        s_c = bool(salidas_corto.iloc[i])

        if en_largo:
            barras_en_pos_largo += 1
            if s_l or barras_en_pos_largo >= hold_max:
                sal_largo_final.iloc[i] = True
                en_largo = False
                barras_en_pos_largo = 0
        elif en_corto:
            barras_en_pos_corto += 1
            if s_c or barras_en_pos_corto >= hold_max:
                sal_corto_final.iloc[i] = True
                en_corto = False
                barras_en_pos_corto = 0
        else:
            if e_l and not e_c:
                ent_largo_final.iloc[i] = True
                en_largo = True
                barras_en_pos_largo = 0
            elif e_c and not e_l:
                ent_corto_final.iloc[i] = True
                en_corto = True
                barras_en_pos_corto = 0

    return ent_largo_final, sal_largo_final, ent_corto_final, sal_corto_final