import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "max_hold": (10, 200, "int"),
}


def _zscore(df_a, df_b, ventana):
    close_a = df_a["close"]
    close_b = df_b["close"]
    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    r = np.log(close_a) - np.log(close_b)
    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()

    media_prev = media.shift(1)
    desv_prev = desv.shift(1)
    r_prev = r.shift(1)

    z = (r_prev - media_prev) / desv_prev
    z = z.replace([np.inf, -np.inf], np.nan)

    return r, media, desv, z, idx


def indicators(df_a, df_b, ventana, z_in, z_out, max_hold):
    r, media, desv, z, idx = _zscore(df_a, df_b, ventana)

    out = pd.DataFrame(index=idx)
    out["spread_log"] = r
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z_score"] = z
    out["z_in"] = z_in
    out["z_out"] = z_out
    out["max_hold"] = max_hold
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, max_hold):
    r, media, desv, z, idx = _zscore(df_a, df_b, ventana)
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        valido = not np.isnan(zi)

        if posicion == 0:
            if valido:
                if zi < -z_in:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif zi > z_in:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            salir_por_reversion = valido and (abs(zi) < z_out)
            salir_por_tiempo = barras_en_posicion >= max_hold
            if salir_por_reversion or salir_por_tiempo:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            salir_por_reversion = valido and (abs(zi) < z_out)
            salir_por_tiempo = barras_en_posicion >= max_hold
            if salir_por_reversion or salir_por_tiempo:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto