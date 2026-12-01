import pandas as pd
import numpy as np

# Ventana larga fija (500 barras, tal como fija la idea) para detectar el
# régimen anómalo del spread. No es un parámetro libre: la idea la define
# como una constante estructural, no como algo a optimizar.
LONG_WINDOW = 500

# Horizonte de salida forzosa en barras (~7.5 días en 1h). Constante fija,
# no es un parámetro libre: si no revirtió en ese plazo se corta, sin más.
MAX_BARS = 180

PARAM_SPACE = {
    "ma_n": (10, 150, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.05, 1.0, "float"),
    "z_stop": (2.5, 6.0, "float"),
    "reg_max": (1.0, 5.0, "float"),
}


def indicators(df_a, df_b, ma_n, z_in, z_out, z_stop, reg_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    spread_mean = spread.rolling(ma_n, min_periods=ma_n).mean()
    spread_std = spread.rolling(ma_n, min_periods=ma_n).std()
    zscore = (spread - spread_mean) / spread_std

    std_long = spread.rolling(LONG_WINDOW, min_periods=LONG_WINDOW).std()
    regime_ratio = spread_std / std_long
    # El filtro de régimen: la desviación de la ventana corta no puede
    # superar reg_max veces la desviación de la ventana larga. Se usa
    # multiplicación (no división) para no depender de que std_long != 0.
    regime_ok = spread_std < (reg_max * std_long)

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "std_long": std_long,
            "regime_ratio": regime_ratio,
            "regime_ok": regime_ok,
            "z_in": z_in,
            "z_out": z_out,
            "z_stop": z_stop,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ma_n, z_in, z_out, z_stop, reg_max):
    ind = indicators(df_a, df_b, ma_n, z_in, z_out, z_stop, reg_max)
    z = ind["zscore"].to_numpy()
    regime_ok = ind["regime_ok"].fillna(False).to_numpy()
    valid = ind["zscore"].notna().to_numpy()

    n = len(df_a)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        if not valid[i]:
            if position != 0:
                bars_in_pos += 1
            continue

        zi = z[i]
        exited_now = False

        if position == 1:
            bars_in_pos += 1
            if abs(zi) < z_out or abs(zi) > z_stop or bars_in_pos >= MAX_BARS:
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0
                exited_now = True
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_out or abs(zi) > z_stop or bars_in_pos >= MAX_BARS:
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0
                exited_now = True

        if position == 0 and not exited_now and regime_ok[i]:
            if zi < -z_in:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_in:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0

    idx = df_a.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )