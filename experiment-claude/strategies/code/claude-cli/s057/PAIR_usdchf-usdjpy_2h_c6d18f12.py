import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_ent": (1.0, 3.0, "float"),
    "z_sal": (0.1, 1.2, "float"),
    "z_stop": (2.5, 6.0, "float"),
    "max_hold": (5, 80, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(ventana).mean()
    desv = spread.rolling(ventana).std()
    z = (spread - media) / desv.replace(0, np.nan)
    desv_mediana = desv.rolling(500).median()
    return spread, media, desv, z, desv_mediana


def indicators(df_a, df_b, ventana, z_ent, z_sal, z_stop, max_hold):
    spread, media, desv, z, desv_mediana = _spread_zscore(df_a, df_b, ventana)
    filtro_vol = desv > desv_mediana

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["filtro_vol"] = filtro_vol
    return out


def generate_signals(df_a, df_b, ventana, z_ent, z_sal, z_stop, max_hold):
    spread, media, desv, z, desv_mediana = _spread_zscore(df_a, df_b, ventana)
    filtro_vol = (desv > desv_mediana).fillna(False)

    z_prev = z.shift(1)

    cruza_abajo_ent = (z_prev >= -z_ent) & (z < -z_ent)
    cruza_arriba_ent = (z_prev <= z_ent) & (z > z_ent)

    raw_entradas_largo = (cruza_abajo_ent & filtro_vol).fillna(False)
    raw_entradas_corto = (cruza_arriba_ent & filtro_vol).fillna(False)

    n = len(df_a)
    entradas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    raw_el = raw_entradas_largo.to_numpy()
    raw_ec = raw_entradas_corto.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        zi_valido = not np.isnan(zi)

        if posicion == 0:
            if raw_el[i] and not raw_ec[i]:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif raw_ec[i] and not raw_el[i]:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False
            if zi_valido:
                if abs(zi) <= z_sal:
                    salir = True
                elif abs(zi) >= z_stop:
                    salir = True
            if barras_en_pos >= max_hold:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto