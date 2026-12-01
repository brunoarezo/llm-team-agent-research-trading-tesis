import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "mult_vol": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, z_entry, z_exit, mult_vol, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]
    vol_a = df_a["volume"]

    ratio = close_a / close_b
    media_ratio = ratio.rolling(window=ventana, min_periods=ventana).mean()
    sigma_ratio = ratio.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (ratio - media_ratio) / sigma_ratio

    media_vol = vol_a.rolling(window=ventana, min_periods=ventana).mean()
    vol_expandido = (vol_a > (mult_vol * media_vol)).astype(float)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media_ratio"] = media_ratio
    out["sigma_ratio"] = sigma_ratio
    out["z"] = z
    out["volumen_eurusd"] = vol_a
    out["media_volumen_eurusd"] = media_vol
    out["volumen_expandido"] = vol_expandido
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, mult_vol, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, mult_vol, hold_max)

    n = len(ind)
    # Copias explícitas y contiguas: nunca se escribe sobre vistas de pandas.
    z = np.array(ind["z"].to_numpy(), dtype=float, copy=True)
    vol_expandido = np.array(ind["volumen_expandido"].to_numpy(), dtype=float, copy=True) > 0.5

    # Arrays booleanos recién creados (siempre modificables) para las cuatro señales.
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    estado = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_trade = 0

    for i in range(n):
        zi = z[i]
        vi = vol_expandido[i]

        if np.isnan(zi):
            continue

        if estado == 0:
            if (zi < -z_entry) and vi:
                estado = 1
                barras_en_trade = 0
                entradas_largo[i] = True
            elif (zi > z_entry) and vi:
                estado = -1
                barras_en_trade = 0
                entradas_corto[i] = True

        elif estado == 1:
            barras_en_trade += 1
            if (abs(zi) < z_exit) or (barras_en_trade >= hold_max):
                salidas_largo[i] = True
                estado = 0
                barras_en_trade = 0

        elif estado == -1:
            barras_en_trade += 1
            if (abs(zi) < z_exit) or (barras_en_trade >= hold_max):
                salidas_corto[i] = True
                estado = 0
                barras_en_trade = 0

    idx = ind.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )