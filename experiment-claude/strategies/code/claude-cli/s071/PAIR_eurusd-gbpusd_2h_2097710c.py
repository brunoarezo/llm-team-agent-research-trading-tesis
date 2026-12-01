import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (40, 300, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
    "percentil_disp": (5.0, 40.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, percentil_disp):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - spread_mean) / spread_std

    # Filtro de dispersion: umbral de percentil de la propia desv. tipica
    # sobre su historia reciente (ventana fija de 500 barras), calculado
    # solo con datos hasta la barra actual (sin lookahead).
    disp_window = 500
    disp_min_periods = min(disp_window, max(ventana, 50))
    disp_threshold = spread_std.rolling(
        window=disp_window, min_periods=disp_min_periods
    ).quantile(percentil_disp / 100.0)

    out = pd.DataFrame(
        {
            "log_a": log_a,
            "log_b": log_b,
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "disp_threshold": disp_threshold,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, percentil_disp):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, percentil_disp)

    z = ind["zscore"].values
    std = ind["spread_std"].values
    thr = ind["disp_threshold"].values
    n = len(z)

    entradas_largo = pd.Series(False, index=ind.index)
    salidas_largo = pd.Series(False, index=ind.index)
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        stdi = std[i]
        thri = thr[i]
        valid = not (np.isnan(zi) or np.isnan(stdi) or np.isnan(thri))

        if position == 1:
            bars_in_pos += 1
            time_out = bars_in_pos >= hold_max
            reverted = valid and abs(zi) < umbral_salida
            if reverted or time_out:
                salidas_largo.iat[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            time_out = bars_in_pos >= hold_max
            reverted = valid and abs(zi) < umbral_salida
            if reverted or time_out:
                salidas_corto.iat[i] = True
                position = 0
                bars_in_pos = 0

        else:
            if valid and stdi > thri:
                if zi < -umbral_entrada:
                    entradas_largo.iat[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > umbral_entrada:
                    entradas_corto.iat[i] = True
                    position = -1
                    bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto