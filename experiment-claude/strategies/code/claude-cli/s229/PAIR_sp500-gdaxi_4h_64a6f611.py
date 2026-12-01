import pandas as pd
import numpy as np

PARAM_SPACE = {
    "beta_n": (30, 150, "int"),
    "lookback": (40, 250, "int"),
    "z_entry": (1.2, 3.0, "float"),
    "z_exit": (0.2, 1.2, "float"),
    "hold_max": (10, 80, "int"),
}


def _spread_z(df_a, df_b, beta_n, lookback):
    r_a = np.log(df_a["close"])
    r_b = np.log(df_b["close"])

    idx = r_a.index.intersection(r_b.index)
    r_a = r_a.reindex(idx)
    r_b = r_b.reindex(idx)

    # beta movil: cov(r_a, r_b) / var(r_b) sobre ventana beta_n, solo pasado
    mean_a = r_a.rolling(beta_n).mean()
    mean_b = r_b.rolling(beta_n).mean()
    cov_ab = (r_a * r_b).rolling(beta_n).mean() - mean_a * mean_b
    var_b = (r_b * r_b).rolling(beta_n).mean() - mean_b * mean_b
    beta = cov_ab / var_b.replace(0.0, np.nan)
    # beta se usa para la barra actual solo si esta disponible (sin adelantar datos)
    beta = beta.shift(1)

    spread = r_a - beta * r_b

    media = spread.rolling(lookback).mean()
    desv = spread.rolling(lookback).std(ddof=0)
    z = (spread - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "r_a": r_a,
            "r_b": r_b,
            "beta": beta,
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, beta_n, lookback, z_entry, z_exit, hold_max):
    out = _spread_z(df_a, df_b, beta_n, lookback)
    out["z_entry"] = z_entry
    out["z_exit"] = z_exit
    return out


def generate_signals(df_a, df_b, beta_n, lookback, z_entry, z_exit, hold_max):
    data = _spread_z(df_a, df_b, beta_n, lookback)
    z = data["z"]
    idx = data.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            # sin dato valido: no se puede evaluar entrada/salida en esta barra
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if zi < -z_entry:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_entry:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salir = (abs(zi) < z_exit) or (zi > z_entry) or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = (abs(zi) < z_exit) or (zi < -z_entry) or (barras_en_pos >= hold_max)
            if salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto