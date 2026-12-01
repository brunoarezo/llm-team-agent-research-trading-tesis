import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "min_disp": (0.3, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _log_ratio(df_a, df_b):
    a = df_a["close"].astype(float)
    b = df_b["close"].astype(float)
    a, b = a.align(b, join="inner")
    return np.log(a / b)


def indicators(df_a, df_b, ventana_z, umbral_z, z_salida, min_disp, hold_max):
    log_ratio = _log_ratio(df_a, df_b)

    media = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desv = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).std()

    # Usar solo información hasta la barra anterior (barras cerradas):
    # la media/desv en t se calculan sobre [t-ventana_z+1, t], que ya
    # corresponden a cierres pasados incluido el actual (barra cerrada actual),
    # sin usar datos futuros.
    z = (log_ratio - media) / desv

    z_prev = z.shift(1)

    disp_mediana = desv.rolling(window=2 * ventana_z, min_periods=2 * ventana_z).median()
    disp_ok = desv >= (disp_mediana * min_disp)

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "desv": desv,
            "z": z,
            "z_prev": z_prev,
            "disp_mediana": disp_mediana,
            "disp_ok": disp_ok,
        }
    )
    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, z_salida, min_disp, hold_max):
    ind = indicators(df_a, df_b, ventana_z, umbral_z, z_salida, min_disp, hold_max)

    z = ind["z"]
    z_prev = ind["z_prev"]
    disp_ok = ind["disp_ok"].fillna(False)

    valid = z.notna() & z_prev.notna() & disp_ok

    # Condición de entrada largo (spread BARATO): z <= -umbral_z y la
    # dislocación sigue abriéndose (z actual menor que el z anterior).
    cond_largo_raw = valid & (z <= -umbral_z) & (z < z_prev)

    # Condición de entrada corto (spread CARO): z >= +umbral_z y la
    # dislocación sigue abriéndose (z actual mayor que el z anterior).
    cond_corto_raw = valid & (z >= umbral_z) & (z > z_prev)

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    cl_raw = cond_largo_raw.values
    cc_raw = cond_corto_raw.values
    valid_vals = valid.values

    for i in range(n):
        zi = z_vals[i]
        v = valid_vals[i]

        if position == 0:
            can_long = bool(cl_raw[i])
            can_short = bool(cc_raw[i]) and not can_long  # exclusividad mutua
            if can_long:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif can_short:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            salir = False
            if v and not np.isnan(zi) and abs(zi) <= z_salida:
                salir = True
            elif bars_in_pos >= hold_max:
                salir = True
            if salir:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            salir = False
            if v and not np.isnan(zi) and abs(zi) <= z_salida:
                salir = True
            elif bars_in_pos >= hold_max:
                salir = True
            if salir:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto