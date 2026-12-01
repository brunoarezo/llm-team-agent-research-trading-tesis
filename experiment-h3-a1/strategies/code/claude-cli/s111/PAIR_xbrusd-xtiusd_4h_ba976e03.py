import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 100, "int"),
    "z_in": (1.0, 3.0, "float"),
    "M": (2, 20, "int"),
    "asym_min": (1.3, 3.5, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df_a, df_b, ventana, z_in, M, asym_min, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(ventana).mean()
    desv = spread.rolling(ventana).std()
    zscore = (spread - media) / desv

    ra = (log_a - log_a.shift(M)).abs()
    rb = (log_b - log_b.shift(M)).abs()

    max_r = np.maximum(ra, rb)
    min_r = np.minimum(ra, rb)
    asym_ratio = pd.Series(
        np.where(min_r > 1e-12, max_r / min_r.replace(0, np.nan), np.inf),
        index=spread.index,
    )
    # cuando ambas patas están completamente quietas (min_r == 0 y max_r == 0)
    # no hay dislocación real: neutraliza el ratio en ese caso puntual
    asym_ratio = asym_ratio.where(~((min_r == 0) & (max_r == 0)), 0.0)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "zscore": zscore,
            "retorno_a": ra,
            "retorno_b": rb,
            "asym_ratio": asym_ratio,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_in, M, asym_min, hold_max):
    ind = indicators(df_a, df_b, ventana, z_in, M, asym_min, hold_max)
    z = ind["zscore"]
    asym_ratio = ind["asym_ratio"]

    idx = df_a.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_out = 0.3  # salida fija cuando el spread ya revirtió a la media
    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.to_numpy()
    asym_vals = asym_ratio.to_numpy()

    for i in range(len(idx)):
        zi = z_vals[i]
        asymi = asym_vals[i]
        if np.isnan(zi) or np.isnan(asymi):
            continue

        if state == 0:
            if zi < -z_in and asymi > asym_min:
                entradas_largo.iloc[i] = True
                state = 1
                bars_in_pos = 0
            elif zi > z_in and asymi > asym_min:
                entradas_corto.iloc[i] = True
                state = -1
                bars_in_pos = 0
        elif state == 1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                state = 0
                bars_in_pos = 0
        elif state == -1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                state = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto