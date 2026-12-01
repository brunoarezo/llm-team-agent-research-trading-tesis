import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_carry": (24, 300, "int"),
    "umbral_drift": (0.05, 1.0, "float"),
    "pct_vol": (0.1, 0.7, "float"),
    "hold_max": (6, 120, "int"),
}


def indicators(df, ventana_carry, umbral_drift, pct_vol, hold_max):
    close = df["close"]

    # retornos logarítmicos de barra a barra
    ret = np.log(close / close.shift(1))

    # arrastre (drift) y volatilidad realizada sobre la ventana_carry,
    # desplazados un periodo para usar solo información ya materializada
    drift_raw = ret.rolling(ventana_carry, min_periods=ventana_carry).mean()
    vol_raw = ret.rolling(ventana_carry, min_periods=ventana_carry).std()

    drift = drift_raw.shift(1)
    vol = vol_raw.shift(1)

    # percentil de volatilidad sobre una ventana de 500 barras cerradas
    # (vol ya está desplazada, por lo que el percentil tampoco mira al futuro)
    min_p = min(100, ventana_carry)
    vol_thresh = vol.rolling(500, min_periods=min_p).quantile(pct_vol)

    out = pd.DataFrame(
        {
            "ret": ret,
            "drift": drift,
            "vol": vol,
            "vol_thresh": vol_thresh,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ventana_carry, umbral_drift, pct_vol, hold_max):
    ind = indicators(df, ventana_carry, umbral_drift, pct_vol, hold_max)
    close = df["close"]

    drift = ind["drift"]
    vol = ind["vol"]
    vol_thresh = ind["vol_thresh"]

    # (1) arrastre negativo normalizado por volatilidad supera el umbral
    cond1 = drift < (-umbral_drift * vol)
    # (2) compresión de volatilidad: vol por debajo de su percentil pct_vol
    cond2 = vol < vol_thresh
    # (3) primer indicio de que el arrastre se detiene: la barra cerrada
    #     sube frente a la anterior
    cond3 = close > close.shift(1)

    raw_entry = (cond1 & cond2 & cond3).fillna(False)
    drift_exit_cond = (drift >= 0).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_vals = raw_entry.to_numpy()
    drift_exit_vals = drift_exit_cond.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if drift_exit_vals[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits