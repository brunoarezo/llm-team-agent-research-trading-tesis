import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ancla_n": (100, 500, "int"),
    "k_entrada": (1.0, 3.0, "float"),
    "impulso_n": (3, 30, "int"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ancla_n, k_entrada, impulso_n, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    L = (log_a - log_b).reindex(df_a.index)

    media = L.rolling(window=ancla_n, min_periods=ancla_n).mean()
    desv = L.rolling(window=ancla_n, min_periods=ancla_n).std(ddof=1)
    z = (L - media) / desv

    impulso = L - L.shift(impulso_n)

    out = pd.DataFrame(
        {
            "log_spread": L,
            "media_ancla": media,
            "desv_ancla": desv,
            "z": z,
            "impulso": impulso,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ancla_n, k_entrada, impulso_n, hold_max):
    ind = indicators(df_a, df_b, ancla_n, k_entrada, impulso_n, hold_max)
    z = ind["z"]
    impulso = ind["impulso"]
    z_prev = z.shift(1)

    cond_entrada_largo = (z < -k_entrada) & (impulso < 0)
    cond_entrada_corto = (z > k_entrada) & (impulso > 0)
    cruce_hacia_arriba = (z_prev < 0) & (z >= 0)
    cruce_hacia_abajo = (z_prev > 0) & (z <= 0)

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valido = (~z.isna()) & (~impulso.isna())

    position = 0
    bars_in_pos = 0

    for i in range(n):
        if not valido.iloc[i]:
            continue

        if position == 0:
            if cond_entrada_largo.iloc[i]:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif cond_entrada_corto.iloc[i]:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if cruce_hacia_arriba.iloc[i] or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if cruce_hacia_abajo.iloc[i] or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto