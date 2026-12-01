import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "disp_min": (0.001, 0.02, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, disp_min, hold_max):
    """
    Spread = log(close_a) - log(close_b) (log-cociente sp500/ndx).
    z-score del spread sobre una ventana movil causal, mas un flag de
    dispersion suficiente (std del spread > disp_min) que exige que la
    dislocacion sea materialmente mayor que el coste de las dos patas.
    """
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    s = np.log(close_a) - np.log(close_b)

    mean_s = s.rolling(window=ventana, min_periods=ventana).mean()
    std_s = s.rolling(window=ventana, min_periods=ventana).std()

    z = (s - mean_s) / std_s

    disp_ok = (std_s > disp_min).astype(float)

    out = pd.DataFrame(
        {
            "s": s,
            "mean_s": mean_s,
            "std_s": std_s,
            "z": z,
            "disp_ok": disp_ok,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, disp_min, hold_max):
    """
    Largo del spread (comprar sp500, vender ndx) cuando z < -z_in y hay
    dispersion suficiente (std(s) > disp_min).
    Corto del spread (vender sp500, comprar ndx) cuando z > z_in con la
    misma condicion de dispersion.
    Salida cuando |z| < z_out o al alcanzar hold_max barras en la posicion.

    Se simula el estado de la posicion con una maquina de estados causal
    (solo usa datos hasta la barra actual) para poder contar correctamente
    las barras mantenidas y para garantizar que las cuatro series salgan
    mutuamente excluyentes bar a bar: nunca se emite una entrada larga y
    una entrada corta a la vez, ni una entrada y una salida a la vez.
    """
    ind = indicators(df_a, df_b, ventana, z_in, z_out, disp_min, hold_max)

    idx = ind.index
    z_vals = ind["z"].to_numpy()
    disp_vals = ind["disp_ok"].to_numpy() > 0.5
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo del spread, -1 = corto del spread
    bars_in_trade = 0

    for i in range(n):
        zi = z_vals[i]
        di = disp_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if di and zi < -z_in:
                entradas_largo[i] = True
                position = 1
                bars_in_trade = 0
            elif di and zi > z_in:
                entradas_corto[i] = True
                position = -1
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            reverted = abs(zi) < z_out
            timed_out = bars_in_trade >= hold_max

            if position == 1 and (reverted or timed_out):
                salidas_largo[i] = True
                position = 0
                bars_in_trade = 0
            elif position == -1 and (reverted or timed_out):
                salidas_corto[i] = True
                position = 0
                bars_in_trade = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto