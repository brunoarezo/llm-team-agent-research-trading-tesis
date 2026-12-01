import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_drop": (0.5, 2.5, "float"),
    "vol_max": (0.35, 0.80, "float"),
    "hold_max": (6, 18, "int"),
}


def indicators(df, k_drop, vol_max, hold_max):
    close = df["close"]

    log_close = np.log(close)
    r6 = log_close - log_close.shift(6)
    r1 = log_close.diff()

    # std autorreferido de r6, ventana constante de 250 barras terminando en t-1
    std_r6 = r6.shift(1).rolling(250).std()
    z_drop = -r6 / std_r6.clip(lower=1e-8)

    sma150 = close.rolling(150).mean()
    sma150_ref = sma150.shift(75)
    struct_gate = (close > sma150) & (sma150 > sma150_ref)

    rv200 = r1.shift(1).rolling(200).std() * math.sqrt(1545)
    vol_gate = rv200 <= vol_max

    sma8 = close.rolling(8).mean()

    out = pd.DataFrame(index=df.index)
    out["r6"] = r6
    out["std_r6"] = std_r6
    out["z_drop"] = z_drop
    out["sma150"] = sma150
    out["sma150_ref"] = sma150_ref
    out["struct_gate"] = struct_gate.astype(float)
    out["rv200"] = rv200
    out["vol_gate"] = vol_gate.astype(float)
    out["sma8"] = sma8

    return out


def generate_signals(df, k_drop, vol_max, hold_max):
    close = df["close"]
    n = len(df)

    ind = indicators(df, k_drop, vol_max, hold_max)

    z_drop = ind["z_drop"]
    struct_gate = ind["struct_gate"] == 1.0
    vol_gate = ind["vol_gate"] == 1.0
    sma8 = ind["sma8"]

    valid = (
        ind["std_r6"].notna()
        & ind["sma150"].notna()
        & ind["sma150_ref"].notna()
        & ind["rv200"].notna()
        & z_drop.notna()
    )

    raw_signal = valid & (z_drop >= k_drop) & struct_gate & vol_gate

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            # Evaluamos señal en el cierre de la barra i-1 (ejecución en apertura de i)
            if i >= 1 and raw_signal.iloc[i - 1]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            # condición de rebote: cierre de la barra anterior > sma8 de esa misma barra
            rebote = (not np.isnan(sma8.iloc[i - 1])) and (close.iloc[i - 1] > sma8.iloc[i - 1])
            if rebote or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits