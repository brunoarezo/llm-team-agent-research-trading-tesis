import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (60, 400, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (20, 150, "int"),
}


def _build_spread(df_a, df_b):
    # df_a = nzdusd, df_b = usdcad
    # serie = log(nzdusd) - log(1/usdcad) = log(nzdusd) + log(usdcad)
    # ambas normalizadas por su primer valor
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    norm_a = close_a / close_a.iloc[0]
    norm_b = close_b / close_b.iloc[0]

    log_a = np.log(norm_a)
    log_b = np.log(norm_b)

    spread = log_a + log_b
    return spread


def indicators(df_a, df_b, ma_long, z_entry, z_exit, hold_max):
    spread = _build_spread(df_a, df_b)

    media = spread.rolling(window=ma_long, min_periods=ma_long).mean()
    desv = spread.rolling(window=ma_long, min_periods=ma_long).std()

    z = (spread - media) / desv.replace(0, np.nan)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["z_entry"] = z_entry
    out["z_exit"] = z_exit
    out["hold_max"] = hold_max

    return out


def generate_signals(df_a, df_b, ma_long, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, ma_long, z_entry, z_exit, hold_max)
    z = ind["z"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    # estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_pos = 0

    for i in range(n):
        zv = z_vals[i]

        if np.isnan(zv):
            # sin datos suficientes: no se puede entrar; si ya hay posición,
            # se mantiene el conteo de barras pero no se puede evaluar salida
            # por z (se deja evolucionar hold_max de todas formas)
            if estado != 0:
                barras_en_pos += 1
                if barras_en_pos >= hold_max:
                    if estado == 1:
                        salidas_largo.iloc[i] = True
                    else:
                        salidas_corto.iloc[i] = True
                    estado = 0
                    barras_en_pos = 0
            continue

        if estado == 0:
            if zv < -z_entry:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif zv > z_entry:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if abs(zv) < z_exit or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if abs(zv) < z_exit or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto