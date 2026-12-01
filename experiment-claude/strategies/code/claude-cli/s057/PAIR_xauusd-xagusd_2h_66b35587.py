import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.2, 1.5, "float"),
    "m_max": (3, 30, "int"),
    "max_hold": (10, 150, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, m_max, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media_spread = spread.rolling(window=ventana, min_periods=ventana).mean()
    std_spread = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - media_spread) / std_spread

    # valor del z-score hace m_max barras: usado para exigir que la
    # desviación se haya formado rápido (no información futura, solo shift positivo)
    zscore_prev_m = zscore.shift(m_max)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media_spread
    out["std_spread"] = std_spread
    out["zscore"] = zscore
    out["zscore_prev_m"] = zscore_prev_m
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, m_max, max_hold):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, m_max, max_hold)
    zscore = ind["zscore"]
    zscore_prev_m = ind["zscore_prev_m"]

    idx = df_a.index
    n = len(idx)

    # condiciones crudas: spread barato/caro Y que hace m_max barras
    # todavía no estuviera en zona extrema (movimiento rápido)
    cond_long_raw = (zscore < -z_in) & (zscore_prev_m > -z_in)
    cond_short_raw = (zscore > z_in) & (zscore_prev_m < z_in)

    z_vals = zscore.to_numpy()
    cl_raw = cond_long_raw.to_numpy()
    cs_raw = cond_short_raw.to_numpy()

    el = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        z = z_vals[i]
        valid = not np.isnan(z)

        if position == 0:
            if valid and cl_raw[i]:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif valid and cs_raw[i]:
                es[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if (valid and z >= -z_out) or bars_in_pos >= max_hold:
                xl[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if (valid and z <= z_out) or bars_in_pos >= max_hold:
                xs[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(xl, index=idx)
    entradas_corto = pd.Series(es, index=idx)
    salidas_corto = pd.Series(xs, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto