import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (100, 500, "int"),
    "entrada": (1.0, 3.0, "float"),
    "salida": (0.1, 1.0, "float"),
    "banda_max": (2.5, 6.0, "float"),
    "hold_max": (24, 300, "int"),
}


def indicators(df_a, df_b, ventana, entrada, salida, banda_max, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    sigma = spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    sigma_safe = sigma.replace(0.0, np.nan)
    z = (spread - media) / sigma_safe

    return pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "sigma": sigma,
            "z": z,
        },
        index=spread.index,
    )


def generate_signals(df_a, df_b, ventana, entrada, salida, banda_max, hold_max):
    ind = indicators(df_a, df_b, ventana, entrada, salida, banda_max, hold_max)
    z = ind["z"]
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    # 0 = plano, 1 = largo el spread, -1 = corto el spread
    position = 0
    bars_in_pos = 0

    for i in range(n):
        zt = z_vals[i]
        if np.isnan(zt):
            continue

        if position == 0:
            # Spread barato: dentro de la banda, no en ruptura
            if zt < -entrada and zt > -banda_max:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            # Spread caro: dentro de la banda, no en ruptura
            elif zt > entrada and zt < banda_max:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            reverted = abs(zt) < salida
            dislocado = abs(zt) >= banda_max
            tiempo_agotado = bars_in_pos >= hold_max
            if reverted or dislocado or tiempo_agotado:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            reverted = abs(zt) < salida
            dislocado = abs(zt) >= banda_max
            tiempo_agotado = bars_in_pos >= hold_max
            if reverted or dislocado or tiempo_agotado:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto