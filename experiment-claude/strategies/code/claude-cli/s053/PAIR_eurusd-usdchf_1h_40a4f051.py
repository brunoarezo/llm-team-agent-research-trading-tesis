import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "z_stop": (2.5, 6.0, "float"),
    "hold_max": (10, 300, "int"),
}


def indicators(df_a, df_b, ventana, z_entry, z_exit, z_stop, hold_max):
    # df_a = eurusd, df_b = usdchf
    # spread = log(eurusd) + log(usdchf) = log(eurchf)  -> el dólar se cancela
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a + log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    zscore = (spread - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["z_entry"] = z_entry
    out["z_exit"] = z_exit
    out["z_stop"] = z_stop
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, z_stop, hold_max)
    z = ind["zscore"]
    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread (largo eurusd/corto usdchf), -1 = corto spread
    bars_held = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_entry:
                entradas_largo.iloc[i] = True
                position = 1
                bars_held = 0
            elif zi > z_entry:
                entradas_corto.iloc[i] = True
                position = -1
                bars_held = 0
        else:
            bars_held += 1
            reversion = abs(zi) < z_exit
            ruptura = abs(zi) > z_stop
            tiempo_agotado = bars_held >= hold_max
            if reversion or ruptura or tiempo_agotado:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_held = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto