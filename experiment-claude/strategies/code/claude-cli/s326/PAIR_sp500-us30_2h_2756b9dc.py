import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "hold_max": (10, 80, "int"),
    "max_deriva": (0.5, 4.0, "float"),
}


def _spread_and_z(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = (log_a - log_b).reindex(df_a.index)

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desvio = spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / desvio.replace(0.0, np.nan)

    media_larga = spread.rolling(2 * ventana, min_periods=2 * ventana).mean()
    desvio_largo = spread.rolling(2 * ventana, min_periods=2 * ventana).std(ddof=0)
    deriva = (media - media_larga) / desvio_largo.replace(0.0, np.nan)

    return spread, media, desvio, z, deriva


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, max_deriva):
    spread, media, desvio, z, deriva = _spread_and_z(df_a, df_b, ventana)
    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desvio"] = desvio
    out["z"] = z
    out["deriva"] = deriva
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max, max_deriva):
    spread, media, desvio, z, deriva = _spread_and_z(df_a, df_b, ventana)
    n = len(df_a)

    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    deriva_vals = deriva.to_numpy()

    filtro_deriva_ok = np.abs(deriva_vals) <= max_deriva
    z_valido = ~np.isnan(z_vals) & ~np.isnan(deriva_vals)

    z_salida_forzada = z_entrada + 2.0

    posicion = 0  # 0 plano, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    ent_largo = np.zeros(n, dtype=bool)
    sal_largo = np.zeros(n, dtype=bool)
    ent_corto = np.zeros(n, dtype=bool)
    sal_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        if not z_valido[i]:
            if posicion != 0:
                barras_en_pos += 1
            continue

        zi = z_vals[i]

        if posicion == 0:
            if filtro_deriva_ok[i] and zi < -z_entrada:
                ent_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif filtro_deriva_ok[i] and zi > z_entrada:
                ent_corto[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) <= z_salida or barras_en_pos >= hold_max or zi < -z_salida_forzada:
                sal_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) <= z_salida or barras_en_pos >= hold_max or zi > z_salida_forzada:
                sal_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo[:] = ent_largo
    salidas_largo[:] = sal_largo
    entradas_corto[:] = ent_corto
    salidas_corto[:] = sal_corto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto