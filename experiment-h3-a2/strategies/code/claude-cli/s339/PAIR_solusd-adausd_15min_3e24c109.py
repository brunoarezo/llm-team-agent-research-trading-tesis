import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "z_stop": (2.5, 6.0, "float"),
    "h_barras": (8, 48, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, z_stop, h_barras):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()
    zscore = (spread - media) / desv
    zscore_prev = zscore.shift(1)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "zscore": zscore,
            "zscore_prev": zscore_prev,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, z_stop, h_barras):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, z_stop, h_barras)
    z = ind["zscore"]
    z_prev = ind["zscore_prev"]

    # Gatillos causales: el spread deja de ampliarse (giro confirmado con la
    # barra previa, sin usar información futura).
    cond_entry_long_raw = (z < -z_in) & (z > z_prev)
    cond_entry_short_raw = (z > z_in) & (z < z_prev)

    n = len(z)
    z_vals = z.to_numpy()
    long_trig = cond_entry_long_raw.to_numpy()
    short_trig = cond_entry_short_raw.to_numpy()

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        exited = False

        if position == 1:
            bars_in_pos += 1
            if zi >= -z_out or abs(zi) >= z_stop or bars_in_pos >= h_barras:
                sl[i] = True
                position = 0
                bars_in_pos = 0
                exited = True
        elif position == -1:
            bars_in_pos += 1
            if zi <= z_out or abs(zi) >= z_stop or bars_in_pos >= h_barras:
                sc[i] = True
                position = 0
                bars_in_pos = 0
                exited = True

        if position == 0 and not exited:
            if long_trig[i]:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif short_trig[i]:
                ec[i] = True
                position = -1
                bars_in_pos = 0

    entradas_largo = pd.Series(el, index=z.index)
    salidas_largo = pd.Series(sl, index=z.index)
    entradas_corto = pd.Series(ec, index=z.index)
    salidas_corto = pd.Series(sc, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto