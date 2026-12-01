import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vent_vol": (10, 40, "int"),
    "pct_vol": (10.0, 40.0, "float"),
    "vent_tend": (20, 100, "int"),
    "pct_vol_salida": (60.0, 90.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, vent_vol, pct_vol, vent_tend, pct_vol_salida, hold_max):
    close = df["close"]

    ret = close.pct_change()
    vol_real = ret.rolling(vent_vol).std()

    vent_rank = 500
    vol_percentil_entrada = vol_real.rolling(vent_rank).apply(
        lambda x: (x < x.iloc[-1]).sum() / len(x) * 100 if x.notna().all() else np.nan,
        raw=False,
    )
    vol_percentil_salida = vol_percentil_entrada

    media_tend = close.rolling(vent_tend).mean()

    out = pd.DataFrame(index=df.index)
    out["vol_real"] = vol_real
    out["vol_percentil"] = vol_percentil_entrada
    out["media_tend"] = media_tend
    out["umbral_entrada"] = pct_vol
    out["umbral_salida"] = pct_vol_salida

    return out


def generate_signals(df, vent_vol, pct_vol, vent_tend, pct_vol_salida, hold_max):
    close = df["close"]
    ind = indicators(df, vent_vol, pct_vol, vent_tend, pct_vol_salida, hold_max)

    vol_real = ind["vol_real"]
    vol_percentil = ind["vol_percentil"]
    media_tend = ind["media_tend"]

    regimen_calma = vol_percentil < pct_vol
    estructura_carry = close > media_tend
    retroceso = close < close.shift(1)

    entradas = (regimen_calma & estructura_carry & retroceso).fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    max_dos_prev = pd.concat([close.shift(1), close.shift(2)], axis=1).max(axis=1)
    regimen_roto = (vol_percentil > pct_vol_salida).fillna(False)

    idx_entradas = np.where(entradas.values)[0]

    for i in idx_entradas:
        nivel_recuperacion = max_dos_prev.iloc[i]
        limite = min(i + hold_max, n - 1)
        if i + 1 > limite:
            continue
        for j in range(i + 1, limite + 1):
            if close.iloc[j] > nivel_recuperacion:
                salidas.iloc[j] = True
                break
            if regimen_roto.iloc[j]:
                salidas.iloc[j] = True
                break
            if j == limite:
                salidas.iloc[j] = True
                break

    return entradas, salidas