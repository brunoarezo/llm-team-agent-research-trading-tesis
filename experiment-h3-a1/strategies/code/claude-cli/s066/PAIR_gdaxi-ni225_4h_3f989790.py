import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "corr_min": (0.0, 0.6, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread_z(df_a, df_b, ventana):
    close_a = df_a["close"]
    close_b = df_b["close"]
    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / desv.replace(0.0, np.nan)

    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()
    corr = ret_a.rolling(ventana, min_periods=ventana).corr(ret_b)

    return spread, media, desv, z, corr


def indicators(df_a, df_b, ventana, z_entrada, z_salida, corr_min, hold_max):
    spread, media, desv, z, corr = _spread_z(df_a, df_b, ventana)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["corr"] = corr
    out["z_entrada"] = z_entrada
    out["z_salida"] = z_salida
    out["corr_min"] = corr_min
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, corr_min, hold_max):
    _, _, _, z, corr = _spread_z(df_a, df_b, ventana)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    corr_vals = corr.to_numpy()

    valido = ~np.isnan(z_vals) & ~np.isnan(corr_vals)
    filtro_corr = valido & (corr_vals > corr_min)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    e_largo = np.zeros(n, dtype=bool)
    s_largo = np.zeros(n, dtype=bool)
    e_corto = np.zeros(n, dtype=bool)
    s_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valido[i]:
            if posicion != 0:
                barras_en_pos += 1
            continue

        zi = z_vals[i]

        if posicion == 0:
            if filtro_corr[i]:
                if zi < -z_entrada:
                    posicion = 1
                    barras_en_pos = 0
                    e_largo[i] = True
                elif zi > z_entrada:
                    posicion = -1
                    barras_en_pos = 0
                    e_corto[i] = True
        else:
            barras_en_pos += 1
            salir_por_reversion = abs(zi) < z_salida
            salir_por_tiempo = barras_en_pos >= hold_max
            if salir_por_reversion or salir_por_tiempo:
                if posicion == 1:
                    s_largo[i] = True
                else:
                    s_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo[:] = e_largo
    salidas_largo[:] = s_largo
    entradas_corto[:] = e_corto
    salidas_corto[:] = s_corto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto