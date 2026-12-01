import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "pct_disp": (30.0, 90.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, z_window, z_entrada, z_salida, pct_disp, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)

    media = log_spread.rolling(window=z_window, min_periods=z_window).mean()
    desv = log_spread.rolling(window=z_window, min_periods=z_window).std()

    z_score = (log_spread - media) / desv.replace(0, np.nan)

    spread_ret = log_spread.diff()
    disp = spread_ret.rolling(window=z_window, min_periods=z_window).std()

    disp_hist_window = 500
    disp_percentil = disp.rolling(
        window=disp_hist_window, min_periods=z_window
    ).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1] * 100.0,
        raw=False,
    )

    out = pd.DataFrame(index=df_a.index)
    out["log_spread"] = log_spread
    out["media"] = media
    out["desv"] = desv
    out["z_score"] = z_score
    out["disp"] = disp
    out["disp_percentil"] = disp_percentil
    return out


def generate_signals(df_a, df_b, z_window, z_entrada, z_salida, pct_disp, hold_max):
    ind = indicators(df_a, df_b, z_window, z_entrada, z_salida, pct_disp, hold_max)
    z = ind["z_score"]
    disp_pct = ind["disp_percentil"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    disp_vals = disp_pct.values

    filtro_disp_ok = np.zeros(n, dtype=bool)
    for i in range(n):
        v = disp_vals[i]
        if not np.isnan(v) and v < pct_disp:
            filtro_disp_ok[i] = True

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if posicion != 0 else 0
            continue

        if posicion == 1:
            barras_en_pos += 1
            salir = (abs(zi) < z_salida) or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = (abs(zi) < z_salida) or (barras_en_pos >= hold_max)
            if salir:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if filtro_disp_ok[i]:
                if zi < -z_entrada:
                    entradas_largo_arr[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > z_entrada:
                    entradas_corto_arr[i] = True
                    posicion = -1
                    barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto