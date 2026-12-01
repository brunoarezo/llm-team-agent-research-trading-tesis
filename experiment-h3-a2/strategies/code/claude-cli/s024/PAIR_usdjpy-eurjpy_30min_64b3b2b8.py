import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_norm": (4, 40, "int"),
    "n_z": (100, 800, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_bars": (10, 200, "int"),
}


def indicators(df_a, df_b, n_norm, n_z, z_entrada, z_salida, hold_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_a = log_a - log_a.shift(n_norm)
    ret_b = log_b - log_b.shift(n_norm)

    spread = ret_a - ret_b

    media = spread.rolling(window=n_z, min_periods=n_z).mean()
    desv = spread.rolling(window=n_z, min_periods=n_z).std()

    z = (spread - media) / desv.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_norm, n_z, z_entrada, z_salida, hold_bars):
    ind = indicators(df_a, df_b, n_norm, n_z, z_entrada, z_salida, hold_bars)
    z = ind["z"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_valid = z.notna()

    z_prev = z.shift(1)
    z_prev_valid = z_prev.notna()

    # Señales crudas de entrada basadas en cruce hacia zona extrema,
    # usando solo el valor de la barra cerrada actual (sin mirar futuro).
    raw_entrada_largo = z_valid & (z < -z_entrada)
    raw_entrada_corto = z_valid & (z > z_entrada)
    raw_salida_por_banda = z_valid & (z.abs() < z_salida)

    # Simulación secuencial de estado para respetar exclusividad,
    # hold_bars, y evitar reentradas mientras la posición sigue abierta.
    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    raw_el = raw_entrada_largo.values
    raw_ec = raw_entrada_corto.values
    raw_sb = raw_salida_por_banda.values

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        if np.isnan(z_vals[i]):
            continue

        if position == 0:
            if raw_el[i]:
                ent_l[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_ec[i]:
                ent_c[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if raw_sb[i] or bars_in_pos >= hold_bars:
                sal_l[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if raw_sb[i] or bars_in_pos >= hold_bars:
                sal_c[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(ent_l, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto