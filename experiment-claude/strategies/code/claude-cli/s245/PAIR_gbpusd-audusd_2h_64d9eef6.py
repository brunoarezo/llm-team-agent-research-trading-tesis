import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
    "percentil_dispersion": (10, 50, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, percentil_dispersion):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    r = (log_a - log_b).reindex(df_a.index)

    media = r.rolling(ventana, min_periods=ventana).mean()
    std = r.rolling(ventana, min_periods=ventana).std()

    z = (r - media) / std.replace(0.0, np.nan)

    ventana_dispersion = int(ventana * 4)
    rank_pct = std.rolling(ventana_dispersion, min_periods=ventana_dispersion).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )
    umbral_dispersion = percentil_dispersion / 100.0
    dispersion_ok = rank_pct >= (1.0 - umbral_dispersion)

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media"] = media
    out["std"] = std
    out["z"] = z
    out["rank_dispersion"] = rank_pct
    out["dispersion_ok"] = dispersion_ok
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, percentil_dispersion):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, percentil_dispersion)
    z = ind["z"]
    dispersion_ok = ind["dispersion_ok"].fillna(False)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    disp_vals = dispersion_ok.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        disp_i = disp_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if disp_i and zi < -umbral_z:
                posicion = 1
                barras_en_posicion = 0
                entradas_largo_arr[i] = True
            elif disp_i and zi > umbral_z:
                posicion = -1
                barras_en_posicion = 0
                entradas_corto_arr[i] = True
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto