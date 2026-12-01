import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "max_barras": (3, 20, "int"),
    "vent_comp": (2, 8, "int"),
}


def _residuo_y_z(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = (log_a - log_b).reindex(df_a.index)
    media = r.rolling(ventana, min_periods=ventana).mean()
    desv = r.rolling(ventana, min_periods=ventana).std(ddof=0)
    z = (r - media) / desv.replace(0.0, np.nan)
    return r, media, desv, z


def indicators(df_a, df_b, ventana, umbral_z, max_barras, vent_comp):
    r, media, desv, z = _residuo_y_z(df_a, df_b, ventana)

    ventana_mediana = vent_comp * ventana
    desv_mediana = desv.rolling(ventana_mediana, min_periods=ventana_mediana).median()
    desv_suficiente = desv > desv_mediana

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media_r"] = media
    out["desv_r"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["desv_suficiente"] = desv_suficiente
    out["umbral_z"] = umbral_z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, max_barras, vent_comp):
    ind = indicators(df_a, df_b, ventana, umbral_z, max_barras, vent_comp)
    z = ind["z"]
    z_prev = z.shift(1)
    desv_suficiente = ind["desv_suficiente"]

    valido = z.notna() & z_prev.notna() & desv_suficiente.fillna(False)

    cruce_baja = (z < -umbral_z) & (z_prev >= -umbral_z)
    cruce_alza = (z > umbral_z) & (z_prev <= umbral_z)

    entradas_largo = (cruce_baja & valido).fillna(False)
    entradas_corto = (cruce_alza & valido).fillna(False)

    # Exclusividad estricta entre las dos entradas (por seguridad, no deberían solaparse).
    solapadas = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~solapadas
    entradas_corto = entradas_corto & ~solapadas

    n = len(z)
    salidas_largo = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    entra_largo_vals = entradas_largo.to_numpy()
    entra_corto_vals = entradas_corto.to_numpy()
    sale_largo_vals = np.zeros(n, dtype=bool)
    sale_corto_vals = np.zeros(n, dtype=bool)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        zi_valido = not np.isnan(zi)

        if en_largo:
            barras_en_pos += 1
            cruza_cero = zi_valido and zi >= 0.0
            expira = barras_en_pos >= max_barras
            if cruza_cero or expira:
                sale_largo_vals[i] = True
                en_largo = False
                barras_en_pos = 0

        if en_corto:
            barras_en_pos += 1
            cruza_cero = zi_valido and zi <= 0.0
            expira = barras_en_pos >= max_barras
            if cruza_cero or expira:
                sale_corto_vals[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entra_largo_vals[i]:
                en_largo = True
                barras_en_pos = 0
            elif entra_corto_vals[i]:
                en_corto = True
                barras_en_pos = 0

    salidas_largo = pd.Series(sale_largo_vals, index=z.index)
    salidas_corto = pd.Series(sale_corto_vals, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto