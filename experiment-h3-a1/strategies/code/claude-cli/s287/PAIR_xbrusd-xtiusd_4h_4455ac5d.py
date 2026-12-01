import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "stop_z": (3.0, 6.0, "float"),
    "hold_max": (10, 90, "int"),
}


def _zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = (log_a - log_b).reindex(df_a.index)

    media = r.rolling(ventana, min_periods=ventana).mean().shift(1)
    sigma = r.rolling(ventana, min_periods=ventana).std().shift(1)

    z = (r - media) / sigma

    sigma_mediana = sigma.rolling(500, min_periods=100).median().shift(1)

    return r, media, sigma, z, sigma_mediana


def indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    r, media, sigma, z, sigma_mediana = _zscore(df_a, df_b, ventana)

    vol_floor = 0.5
    filtro_vol = sigma > (vol_floor * sigma_mediana)

    out = pd.DataFrame(index=df_a.index)
    out["log_spread"] = r
    out["media_movil"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["sigma_mediana_larga"] = sigma_mediana
    out["filtro_vol_ok"] = filtro_vol

    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    r, media, sigma, z, sigma_mediana = _zscore(df_a, df_b, ventana)

    vol_floor = 0.5
    filtro_vol = sigma > (vol_floor * sigma_mediana)
    valido = z.notna() & sigma_mediana.notna() & filtro_vol

    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 1 = largo spread, -1 = corto spread, 0 = plano
    barras_en_pos = 0

    z_vals = z.values
    valido_vals = valido.values
    idx = df_a.index

    for i in range(len(idx)):
        zi = z_vals[i]
        ok = valido_vals[i]

        if posicion == 0:
            if ok and zi < -entry_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif ok and zi > entry_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False

            if not np.isnan(zi):
                if abs(zi) <= exit_z:
                    salir = True
                elif posicion == 1 and zi < -stop_z:
                    salir = True
                elif posicion == -1 and zi > stop_z:
                    salir = True

            if barras_en_pos >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto