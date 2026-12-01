import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_ancla": (100, 400, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 80, "int"),
}


def _ratio_zscore(df_a, df_b, ventana_ancla):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx_comun = close_a.index.intersection(close_b.index)
    close_a = close_a.reindex(idx_comun).sort_index()
    close_b = close_b.reindex(idx_comun).sort_index()

    ratio = close_a / close_b
    media = ratio.rolling(window=ventana_ancla, min_periods=ventana_ancla).mean()
    desv = ratio.rolling(window=ventana_ancla, min_periods=ventana_ancla).std()
    z = (ratio - media) / desv.replace(0.0, np.nan)

    return ratio, media, desv, z


def indicators(df_a, df_b, ventana_ancla, z_entrada, z_salida, hold_max):
    ratio, media, desv, z = _ratio_zscore(df_a, df_b, ventana_ancla)

    out = pd.DataFrame(index=ratio.index)
    out["ratio"] = ratio
    out["media_ancla"] = media
    out["desv_ancla"] = desv
    out["z"] = z
    out["z_abs"] = z.abs()
    return out


def generate_signals(df_a, df_b, ventana_ancla, z_entrada, z_salida, hold_max):
    ratio, media, desv, z = _ratio_zscore(df_a, df_b, ventana_ancla)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if posicion != 0:
                barras_en_pos += 1
                if barras_en_pos >= hold_max:
                    if posicion == 1:
                        sal_l[i] = True
                    else:
                        sal_c[i] = True
                    posicion = 0
                    barras_en_pos = 0
            continue

        if posicion == 0:
            if zi < -z_entrada:
                ent_l[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_entrada:
                ent_c[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = abs(zi) <= z_salida or barras_en_pos >= hold_max

            if salir:
                if posicion == 1:
                    sal_l[i] = True
                else:
                    sal_c[i] = True
                posicion = 0
                barras_en_pos = 0

                # Permite re-entrada inmediata en la misma barra si el
                # umbral contrario ya se cumple (evita quedarse fuera
                # de mercado por una sola barra de solape).
                if zi < -z_entrada:
                    ent_l[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > z_entrada:
                    ent_c[i] = True
                    posicion = -1
                    barras_en_pos = 0

    entradas_largo = pd.Series(ent_l, index=z.index)
    salidas_largo = pd.Series(sal_l, index=z.index)
    entradas_corto = pd.Series(ent_c, index=z.index)
    salidas_corto = pd.Series(sal_c, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto