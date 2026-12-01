import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ventana": (6, 20, "int"),
    "umbral_entrada": (0.50, 0.75, "float"),
    "hold_max": (10, 35, "int"),
}


def indicators(df, n_ventana, umbral_entrada, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low
    clv = pd.Series(0.50, index=df.index, dtype=float)
    valido = rango > 0
    clv[valido] = (close[valido] - low[valido]) / rango[valido]

    b = (clv >= 0.50).astype(float)
    cuota = b.rolling(window=n_ventana, min_periods=n_ventana).mean()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["clv"] = clv
    out["b"] = b
    out["cuota"] = cuota
    return out


def generate_signals(df, n_ventana, umbral_entrada, hold_max):
    umbral_salida = 0.32

    ind = indicators(df, n_ventana, umbral_entrada, hold_max)
    cuota = ind["cuota"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    if hasattr(df.index, "hour"):
        hora = df.index.hour
    else:
        hora = np.zeros(n, dtype=int)

    cuota_vals = cuota.to_numpy()
    hora_vals = np.asarray(hora)

    in_position = False
    entry_idx = -1
    pending_exit = False

    for i in range(n):
        c = cuota_vals[i]
        if np.isnan(c):
            continue

        if not in_position:
            if (c >= umbral_entrada) and (hora_vals[i] != 0):
                entries.iat[i] = True
                in_position = True
                entry_idx = i
                pending_exit = False
            continue

        # en posicion
        if not pending_exit:
            tiempo_cumplido = (i - entry_idx) >= hold_max
            cuota_baja = c <= umbral_salida
            if tiempo_cumplido or cuota_baja:
                pending_exit = True

        if pending_exit:
            if hora_vals[i] != 0:
                exits.iat[i] = True
                in_position = False
                pending_exit = False
                entry_idx = -1

    return entries, exits