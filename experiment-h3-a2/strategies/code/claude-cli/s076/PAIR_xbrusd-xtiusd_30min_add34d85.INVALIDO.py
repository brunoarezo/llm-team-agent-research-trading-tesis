import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (10, 100, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "min_desv": (0.0005, 0.02, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, min_desv, max_hold):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx, "close"].astype(float)
    b = df_b.loc[idx, "close"].astype(float)

    ratio = np.log(a) - np.log(b)
    media = ratio.rolling(ventana, min_periods=ventana).mean()
    desv = ratio.rolling(ventana, min_periods=ventana).std(ddof=0)

    desv_safe = desv.where(desv > 0)
    z = (ratio - media) / desv_safe

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "media": media,
            "desv": desv,
            "z": z,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, min_desv, max_hold):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, min_desv, max_hold)
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = ind["z"].to_numpy()
    desv_vals = ind["desv"].to_numpy()

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    entry_bar = -1

    for i in range(n):
        zi = z_vals[i]
        di = desv_vals[i]

        if np.isnan(zi) or np.isnan(di):
            continue

        amplitude_ok = di > min_desv

        if position == 0:
            if amplitude_ok and zi <= -entry_z:
                entradas_largo.iloc[i] = True
                position = 1
                entry_bar = i
            elif amplitude_ok and zi >= entry_z:
                entradas_corto.iloc[i] = True
                position = -1
                entry_bar = i

        elif position == 1:
            held = i - entry_bar
            if abs(zi) <= exit_z or held >= max_hold:
                salidas_largo.iloc[i] = True
                position = 0
                entry_bar = -1

        elif position == -1:
            held = i - entry_bar
            if abs(zi) <= exit_z or held >= max_hold:
                salidas_corto.iloc[i] = True
                position = 0
                entry_bar = -1

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto