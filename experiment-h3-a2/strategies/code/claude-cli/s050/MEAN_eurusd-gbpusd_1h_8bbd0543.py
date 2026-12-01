import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (4, 48, "int"),
    "hora_ini": (6, 10, "int"),
    "hora_fin": (14, 18, "int"),
}


def _spread_z(df_a, df_b, ventana):
    s = np.log(df_a["close"]) - np.log(df_b["close"])
    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (s - media) / desv
    return s, media, desv, z


def indicators(df_a, df_b, ventana, umbral_z, hold_max, hora_ini, hora_fin):
    s, media, desv, z = _spread_z(df_a, df_b, ventana)
    hora = pd.Series(df_a.index.hour, index=df_a.index)
    en_sesion = (hora >= hora_ini) & (hora < hora_fin)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["en_sesion"] = en_sesion
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, hold_max, hora_ini, hora_fin):
    ind = indicators(df_a, df_b, ventana, umbral_z, hold_max, hora_ini, hora_fin)
    z = ind["z"]
    en_sesion = ind["en_sesion"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    sesion_vals = en_sesion.to_numpy()
    valido = ~np.isnan(z_vals)

    pos = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valido[i]:
            continue

        zi = z_vals[i]
        sesion_i = sesion_vals[i]

        if pos == 1:
            barras_en_pos += 1
            fin_sesion = (not sesion_i) and (
                i > 0 and sesion_vals[i - 1] if i > 0 else False
            )
            cruce_cero = zi >= 0
            forzar_fin_sesion = not sesion_i
            if cruce_cero or barras_en_pos >= hold_max or forzar_fin_sesion:
                sal_l[i] = True
                pos = 0
                barras_en_pos = 0
        elif pos == -1:
            barras_en_pos += 1
            cruce_cero = zi <= 0
            forzar_fin_sesion = not sesion_i
            if cruce_cero or barras_en_pos >= hold_max or forzar_fin_sesion:
                sal_c[i] = True
                pos = 0
                barras_en_pos = 0

        if pos == 0 and sesion_i:
            if zi < -umbral_z:
                ent_l[i] = True
                pos = 1
                barras_en_pos = 0
            elif zi > umbral_z:
                ent_c[i] = True
                pos = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_l, index=z.index)
    salidas_largo = pd.Series(sal_l, index=z.index)
    entradas_corto = pd.Series(ent_c, index=z.index)
    salidas_corto = pd.Series(sal_c, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto