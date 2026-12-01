import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (30, 150, "int"),      # ventana del z-score del log-cociente (idea: 60-120 barras)
    "z_in": (1.0, 3.0, "float"),  # umbral de entrada del z-score
    "z_out": (0.0, 1.5, "float"), # umbral de salida (retorno hacia la media)
    "disp_n": (100, 400, "int"),  # ventana para la mediana de dispersion historica
    "hold_max": (10, 100, "int"), # barras maximas en posicion
}


def indicators(df_a, df_b, z_n, z_in, z_out, disp_n, hold_max):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    log_ratio = np.log(close_a) - np.log(close_b)
    roll_mean = log_ratio.rolling(window=z_n, min_periods=z_n).mean()
    roll_std = log_ratio.rolling(window=z_n, min_periods=z_n).std(ddof=0)
    zscore = (log_ratio - roll_mean) / roll_std

    # dispersion minima: la desviacion tipica actual debe superar su propia
    # mediana historica (ventana disp_n) para considerar el spread "vivo"
    median_disp = roll_std.rolling(window=disp_n, min_periods=disp_n).median()
    dispersion_ok = roll_std > median_disp

    out = pd.DataFrame(index=close_a.index)
    out["log_ratio"] = log_ratio
    out["roll_mean"] = roll_mean
    out["roll_std"] = roll_std
    out["zscore"] = zscore
    out["median_disp"] = median_disp
    out["dispersion_ok"] = dispersion_ok
    out["z_in"] = float(z_in)
    out["z_out"] = float(z_out)
    out["hold_max"] = float(hold_max)
    return out


def generate_signals(df_a, df_b, z_n, z_in, z_out, disp_n, hold_max):
    ind = indicators(df_a, df_b, z_n, z_in, z_out, disp_n, hold_max)

    idx = ind.index
    n = len(idx)

    z_vals = ind["zscore"].to_numpy(copy=True)
    disp_vals = ind["dispersion_ok"].to_numpy(copy=True)

    # Arrays nuevos y escribibles: se evita el fallo de "read-only" que
    # aparece al intentar mutar arrays derivados directamente de columnas
    # de un DataFrame (p.ej. vistas de .values).
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        di = bool(disp_vals[i])

        if np.isnan(zi):
            continue

        if position == 0:
            if di and zi < -z_in:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif di and zi > z_in:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if zi >= -z_out or bars_in_pos >= hold_max:
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if zi <= z_out or bars_in_pos >= hold_max:
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )