import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 100, "int"),
    "k_diff": (1.0, 3.0, "float"),
    "u_mov": (1.0, 3.0, "float"),
    "frac_quiet": (0.1, 0.9, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, k_diff, u_mov, frac_quiet, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))

    std_a = ret_a.rolling(ventana).std()
    std_b = ret_b.rolling(ventana).std()

    z_a = ret_a / std_a
    z_b = ret_b / std_b
    z_a = z_a.replace([np.inf, -np.inf], np.nan)
    z_b = z_b.replace([np.inf, -np.inf], np.nan)

    diff_z = z_a - z_b

    out = pd.DataFrame(
        {
            "ret_a": ret_a,
            "ret_b": ret_b,
            "std_a": std_a,
            "std_b": std_b,
            "z_a": z_a,
            "z_b": z_b,
            "diff_z": diff_z,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, k_diff, u_mov, frac_quiet, hold_max):
    ind = indicators(df_a, df_b, ventana, k_diff, u_mov, frac_quiet, hold_max)
    z_a = ind["z_a"]
    z_b = ind["z_b"]
    diff_z = ind["diff_z"]

    quiet_thr = u_mov * frac_quiet

    # Dislocación de una sola pata: una pata se mueve fuerte (|z|>u_mov)
    # mientras la otra permanece quieta (|z|<quiet_thr), sin importar cuál
    # de las dos sea la que se mueve.
    dislocated = ((z_a.abs() > u_mov) & (z_b.abs() < quiet_thr)) | (
        (z_b.abs() > u_mov) & (z_a.abs() < quiet_thr)
    )

    valid = diff_z.notna() & z_a.notna() & z_b.notna()

    raw_long = (diff_z < -k_diff) & dislocated & valid
    raw_short = (diff_z > k_diff) & dislocated & valid

    idx = diff_z.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    diff_vals = diff_z.to_numpy()
    valid_vals = valid.to_numpy()
    raw_long_vals = raw_long.to_numpy()
    raw_short_vals = raw_short.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(len(idx)):
        d = diff_vals[i]
        v = valid_vals[i]

        if position == 0:
            if v and raw_long_vals[i]:
                entradas_largo.iat[i] = True
                position = 1
                bars_held = 0
            elif v and raw_short_vals[i]:
                entradas_corto.iat[i] = True
                position = -1
                bars_held = 0

        elif position == 1:
            bars_held += 1
            cruce_cero = v and d >= 0.0
            agotado = bars_held >= hold_max
            if cruce_cero or agotado:
                salidas_largo.iat[i] = True
                position = 0
                bars_held = 0

        elif position == -1:
            bars_held += 1
            cruce_cero = v and d <= 0.0
            agotado = bars_held >= hold_max
            if cruce_cero or agotado:
                salidas_corto.iat[i] = True
                position = 0
                bars_held = 0

    entradas_largo = entradas_largo.reindex(df_a.index, fill_value=False)
    salidas_largo = salidas_largo.reindex(df_a.index, fill_value=False)
    entradas_corto = entradas_corto.reindex(df_a.index, fill_value=False)
    salidas_corto = salidas_corto.reindex(df_a.index, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto