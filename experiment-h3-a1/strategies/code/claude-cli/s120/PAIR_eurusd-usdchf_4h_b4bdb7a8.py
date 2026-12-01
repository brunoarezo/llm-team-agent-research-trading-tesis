import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (60, 300, "int"),
    "s_in": (1.0, 3.0, "float"),
    "s_out": (0.2, 1.5, "float"),
    "hold_max": (15, 90, "int"),
}


def indicators(df_a, df_b, ventana, s_in, s_out, hold_max):
    """
    df_a = eurusd, df_b = usdchf.
    Normaliza cada serie a su z-score propio sobre una ventana móvil W=ventana
    y construye el spread s = z(eurusd) + z(usdchf), que cancela el dólar y
    deja el diferencial euro-franco.
    """
    close_a = df_a["close"]
    close_b = df_b["close"]

    media_a = close_a.rolling(window=ventana, min_periods=ventana).mean()
    desv_a = close_a.rolling(window=ventana, min_periods=ventana).std()
    media_b = close_b.rolling(window=ventana, min_periods=ventana).mean()
    desv_b = close_b.rolling(window=ventana, min_periods=ventana).std()

    z_a = (close_a - media_a) / desv_a
    z_b = (close_b - media_b) / desv_b
    spread = z_a + z_b

    out = pd.DataFrame(index=df_a.index)
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["spread"] = spread
    out["umbral_entrada_sup"] = s_in
    out["umbral_entrada_inf"] = -s_in
    out["umbral_salida"] = s_out
    return out


def generate_signals(df_a, df_b, ventana, s_in, s_out, hold_max):
    """
    Largo el spread (comprar eurusd, vender usdchf) cuando s < -s_in.
    Corto el spread (vender eurusd, comprar usdchf) cuando s > +s_in.
    Se cierra cuando |s| < s_out o al llegar a hold_max barras en posición.
    Máquina de estados secuencial: garantiza exclusividad entre las cuatro series.
    """
    ind = indicators(df_a, df_b, ventana, s_in, s_out, hold_max)
    spread = ind["spread"]
    n = len(spread)
    idx = spread.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    spread_vals = spread.to_numpy()

    for i in range(n):
        s = spread_vals[i]
        if np.isnan(s):
            continue

        if state == 0:
            if s < -s_in:
                entradas_largo.iat[i] = True
                state = 1
                bars_in_pos = 0
            elif s > s_in:
                entradas_corto.iat[i] = True
                state = -1
                bars_in_pos = 0

        elif state == 1:
            bars_in_pos += 1
            if abs(s) < s_out or bars_in_pos >= hold_max:
                salidas_largo.iat[i] = True
                state = 0
                bars_in_pos = 0

        elif state == -1:
            bars_in_pos += 1
            if abs(s) < s_out or bars_in_pos >= hold_max:
                salidas_corto.iat[i] = True
                state = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto