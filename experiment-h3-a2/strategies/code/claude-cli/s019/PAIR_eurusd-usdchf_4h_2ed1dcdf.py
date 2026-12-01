import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_larga": (60, 300, "int"),
    "z_ent": (1.0, 3.0, "float"),
    "z_sal": (0.1, 1.0, "float"),
    "hold_max": (20, 300, "int"),
}


def _normalizada(close, n_larga):
    log_p = np.log(close)
    media = log_p.rolling(n_larga, min_periods=n_larga).mean()
    desv = log_p.rolling(n_larga, min_periods=n_larga).std(ddof=0)
    return (log_p - media) / desv


def indicators(df_a, df_b, n_larga, z_ent, z_sal, hold_max):
    norm_a = _normalizada(df_a["close"], n_larga)
    norm_b = _normalizada(df_b["close"], n_larga)

    spread = norm_a - norm_b
    media_spread = spread.rolling(n_larga, min_periods=n_larga).mean()
    desv_spread = spread.rolling(n_larga, min_periods=n_larga).std(ddof=0)
    z = (spread - media_spread) / desv_spread

    out = pd.DataFrame(index=df_a.index)
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["spread"] = spread
    out["media_spread"] = media_spread
    out["desv_spread"] = desv_spread
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_larga, z_ent, z_sal, hold_max):
    ind = indicators(df_a, df_b, n_larga, z_ent, z_sal, hold_max)
    z = ind["z"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valido = z.notna()

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_abiertas = 0

    z_vals = z.values
    valido_vals = valido.values

    for i in range(n):
        if not valido_vals[i]:
            continue

        zi = z_vals[i]

        if posicion == 0:
            if zi <= -z_ent:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_abiertas = 0
            elif zi >= z_ent:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_abiertas = 0
        elif posicion == 1:
            barras_abiertas += 1
            if zi >= -z_sal or barras_abiertas >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_abiertas = 0
        elif posicion == -1:
            barras_abiertas += 1
            if zi <= z_sal or barras_abiertas >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_abiertas = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto