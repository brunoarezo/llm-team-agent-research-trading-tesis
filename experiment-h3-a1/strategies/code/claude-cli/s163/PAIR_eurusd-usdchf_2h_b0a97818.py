import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "vol_floor": (0.3, 1.2, "float"),
    "hold_max": (10, 150, "int"),
}


def _residuo(df_a, df_b):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = log_a + log_b
    r = r.reindex(df_a.index.union(df_b.index)).sort_index()
    r = r.reindex(df_a.index)
    return r


def indicators(df_a, df_b, n_z, z_in, z_out, vol_floor, hold_max):
    r = _residuo(df_a, df_b)

    media = r.rolling(window=n_z, min_periods=n_z).mean()
    desv = r.rolling(window=n_z, min_periods=n_z).std(ddof=0)

    ventana_larga = 4 * n_z
    desv_larga = r.rolling(window=ventana_larga, min_periods=ventana_larga).std(ddof=0)

    z = (r - media) / desv.replace(0.0, np.nan)

    vol_activa = desv > (desv_larga * vol_floor)

    out = pd.DataFrame(index=df_a.index)
    out["residuo"] = r
    out["media"] = media
    out["desv"] = desv
    out["desv_larga"] = desv_larga
    out["z"] = z
    out["vol_activa"] = vol_activa
    return out


def generate_signals(df_a, df_b, n_z, z_in, z_out, vol_floor, hold_max):
    ind = indicators(df_a, df_b, n_z, z_in, z_out, vol_floor, hold_max)
    z = ind["z"]
    vol_activa = ind["vol_activa"].fillna(False)

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_pos = 0
    # Bandera de "rearmado": tras salir, no se reentra hasta que z vuelva
    # a estar dentro de la banda neutral (|z| < z_in) y cruce de nuevo.
    armado = True

    z_vals = z.to_numpy()
    vol_vals = vol_activa.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        vi = vol_vals[i]

        if np.isnan(zi):
            continue

        if estado == 0:
            # Rearmar cuando el z-score vuelve a la zona neutral
            if abs(zi) < z_in:
                armado = True

            if armado and vi:
                if zi < -z_in:
                    entradas_largo.iloc[i] = True
                    estado = 1
                    barras_en_pos = 0
                    armado = False
                elif zi > z_in:
                    entradas_corto.iloc[i] = True
                    estado = -1
                    barras_en_pos = 0
                    armado = False
        else:
            barras_en_pos += 1
            salir_por_reversion = abs(zi) <= z_out
            salir_por_tiempo = barras_en_pos >= hold_max

            if estado == 1 and (salir_por_reversion or salir_por_tiempo):
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
            elif estado == -1 and (salir_por_reversion or salir_por_tiempo):
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto