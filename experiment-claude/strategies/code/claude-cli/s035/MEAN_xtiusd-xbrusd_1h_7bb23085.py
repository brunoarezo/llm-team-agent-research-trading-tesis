import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "z_stop": (2.5, 6.0, "float"),
    "max_bars": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, z_stop, max_bars):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    sigma = spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / sigma
    z_prev = z.shift(1)

    vol_a_median = df_a["volume"].rolling(20, min_periods=20).median()
    vol_b_median = df_b["volume"].rolling(20, min_periods=20).median()
    liquido = (df_a["volume"] > vol_a_median) & (df_b["volume"] > vol_b_median)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media_spread": media,
            "sigma_spread": sigma,
            "z": z,
            "z_prev": z_prev,
            "vol_a_median20": vol_a_median,
            "vol_b_median20": vol_b_median,
            "liquido": liquido,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, z_stop, max_bars):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, z_stop, max_bars)

    z = ind["z"]
    z_prev = ind["z_prev"]
    liquido = ind["liquido"].fillna(False)
    valido = z.notna() & z_prev.notna()

    z_vals = z.to_numpy()
    z_prev_vals = z_prev.to_numpy()
    liquido_vals = liquido.to_numpy()
    valido_vals = valido.to_numpy()

    n = len(z_vals)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valido_vals[i]:
            continue

        zi = z_vals[i]
        zpi = z_prev_vals[i]
        liq = liquido_vals[i]

        if posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_out or abs(zi) > z_stop or barras_en_pos >= max_bars:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
                continue
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_out or abs(zi) > z_stop or barras_en_pos >= max_bars:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0
                continue

        if posicion == 0:
            if liq and zi < -z_in and zi > zpi:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif liq and zi > z_in and zi < zpi:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto