import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_ret": (2, 12, "int"),
    "ventana_z": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread_z(df_a, df_b, ventana_ret, ventana_z):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r_a = log_a.diff(ventana_ret)
    r_b = log_b.diff(ventana_ret)

    idx = df_a.index.intersection(df_b.index)
    r_a = r_a.reindex(idx)
    r_b = r_b.reindex(idx)

    spread = r_a - r_b

    media = spread.rolling(window=ventana_z, min_periods=ventana_z).mean()
    sigma = spread.rolling(window=ventana_z, min_periods=ventana_z).std(ddof=0)

    z = (spread - media) / sigma.replace(0.0, np.nan)

    return spread, media, sigma, z, idx


def indicators(df_a, df_b, ventana_ret, ventana_z, z_in, z_out, hold_max):
    spread, media, sigma, z, idx = _spread_z(df_a, df_b, ventana_ret, ventana_z)

    horas = pd.Series(idx.hour, index=idx)
    en_ventana = (horas >= 7) & (horas <= 9)

    out = pd.DataFrame(index=idx)
    out["r_a"] = np.log(df_a["close"]).diff(ventana_ret).reindex(idx)
    out["r_b"] = np.log(df_b["close"]).diff(ventana_ret).reindex(idx)
    out["spread"] = spread
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["en_ventana"] = en_ventana

    return out


def generate_signals(df_a, df_b, ventana_ret, ventana_z, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, ventana_ret, ventana_z, z_in, z_out, hold_max)
    idx = ind.index
    z = ind["z"]
    en_ventana = ind["en_ventana"]

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    ventana_vals = en_ventana.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        valido = ventana_vals[i] and not np.isnan(zi)

        if posicion == 0:
            if valido:
                if zi < -z_in:
                    entradas_largo[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > z_in:
                    entradas_corto[i] = True
                    posicion = -1
                    barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salir = (not np.isnan(zi) and abs(zi) < z_out) or barras_en_pos >= hold_max
            if salir:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = (not np.isnan(zi) and abs(zi) < z_out) or barras_en_pos >= hold_max
            if salir:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto