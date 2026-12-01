import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _alinear(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    return df_a.loc[idx], df_b.loc[idx], idx


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    a, b, idx = _alinear(df_a, df_b)

    log_ratio = np.log(a["close"]) - np.log(b["close"])

    # media y desviacion usan solo datos hasta la barra previa (shift(1) tras el rolling)
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean().shift(1)
    desviacion = log_ratio.rolling(window=ventana, min_periods=ventana).std(ddof=0).shift(1)

    z = (log_ratio - media) / desviacion

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max)
    z = ind["z"]
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barra_entrada = -1

    for i in range(n):
        zi = z_vals[i]
        valido = not np.isnan(zi)

        if posicion == 0:
            if valido and zi < -entry_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barra_entrada = i
            elif valido and zi > entry_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barra_entrada = i

        elif posicion == 1:
            expiro = (i - barra_entrada) >= hold_max
            reversion = valido and abs(zi) < exit_z
            if reversion or expiro:
                salidas_largo.iloc[i] = True
                posicion = 0
                barra_entrada = -1

        elif posicion == -1:
            expiro = (i - barra_entrada) >= hold_max
            reversion = valido and abs(zi) < exit_z
            if reversion or expiro:
                salidas_corto.iloc[i] = True
                posicion = 0
                barra_entrada = -1

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto