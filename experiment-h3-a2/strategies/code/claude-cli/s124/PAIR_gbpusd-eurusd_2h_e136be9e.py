import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _residuo_ultimo(arr):
    n = len(arr)
    x = np.arange(n, dtype=float)
    x_mean = x.mean()
    y_mean = arr.mean()
    denom = ((x - x_mean) ** 2).sum()
    if denom == 0:
        return 0.0
    b = ((x - x_mean) * (arr - y_mean)).sum() / denom
    a = y_mean - b * x_mean
    y_hat_ultimo = a + b * x[-1]
    return arr[-1] - y_hat_ultimo


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    ventana = int(ventana)

    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a - log_b

    resid = s.rolling(window=ventana, min_periods=ventana).apply(_residuo_ultimo, raw=True)
    std_resid = resid.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    std_resid_safe = std_resid.replace(0.0, np.nan)
    z = resid / std_resid_safe

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["resid"] = resid
    out["std_resid"] = std_resid
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max)
    idx = ind.index
    zvals = ind["zscore"].values
    n = len(idx)
    hold_max_int = int(hold_max)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zt = zvals[i]

        if estado == 0:
            if not np.isnan(zt):
                if zt < -umbral_z:
                    entradas_largo[i] = True
                    estado = 1
                    barras_en_pos = 0
                elif zt > umbral_z:
                    entradas_corto[i] = True
                    estado = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False

            if not np.isnan(zt):
                if estado == 1:
                    if zt >= 0.0 or abs(zt) < umbral_salida:
                        salir = True
                else:
                    if zt <= 0.0 or abs(zt) < umbral_salida:
                        salir = True

            if barras_en_pos >= hold_max_int:
                salir = True

            if salir:
                if estado == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                estado = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto