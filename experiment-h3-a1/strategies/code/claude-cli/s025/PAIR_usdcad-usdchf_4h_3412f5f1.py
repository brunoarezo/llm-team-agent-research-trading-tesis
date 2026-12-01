import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_norm": (20, 200, "int"),
    "n_z": (10, 100, "int"),
    "z_ent": (1.0, 3.0, "float"),
    "z_sal": (0.1, 1.0, "float"),
    "max_barras": (10, 120, "int"),
}


def indicators(df_a, df_b, n_norm, n_z, z_ent, z_sal, max_barras):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    media_a = log_a.rolling(n_norm).mean()
    media_b = log_b.rolling(n_norm).mean()

    norm_a = log_a / media_a
    norm_b = log_b / media_b

    spread = norm_a - norm_b

    spread_media = spread.rolling(n_z).mean()
    spread_std = spread.rolling(n_z).std()

    z = (spread - spread_media) / spread_std.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["spread"] = spread
    out["spread_media"] = spread_media
    out["spread_std"] = spread_std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_norm, n_z, z_ent, z_sal, max_barras):
    ind = indicators(df_a, df_b, n_norm, n_z, z_ent, z_sal, max_barras)
    z = ind["z"]

    # Usar el z-score de la barra anterior (dato ya cerrado) para decidir en la barra actual
    z_prev = z.shift(1)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z_prev.values

    for i in range(n):
        zi = z_vals[i]

        if posicion == 0:
            if not math.isnan(zi):
                if zi < -z_ent:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > z_ent:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            recentrado = (not math.isnan(zi)) and (abs(zi) < z_sal)
            agotado = barras_en_pos >= max_barras

            if posicion == 1 and (recentrado or agotado):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and (recentrado or agotado):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto