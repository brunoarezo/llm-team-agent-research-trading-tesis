import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (24, 300, "int"),
    "entry_z": (1.0, 3.5, "float"),
    "exit_z": (0.0, 1.5, "float"),
    "max_bars": (12, 300, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, max_bars):
    # ratio en log para que sea simétrico entre subidas y bajadas
    log_ratio = np.log(df_a["close"]) - np.log(df_b["close"])

    media = log_ratio.rolling(lookback).mean()
    desv = log_ratio.rolling(lookback).std()
    desv_segura = desv.replace(0.0, np.nan)

    zscore = (log_ratio - media) / desv_segura

    # variación del z-score en las últimas 6 barras (solo pasado, shift positivo)
    z_momentum = zscore - zscore.shift(6)

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "desv": desv,
            "zscore": zscore,
            "z_momentum": z_momentum,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, max_bars):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, max_bars)
    z = ind["zscore"]
    z_mom = ind["z_momentum"]

    # condiciones de disparo: la dislocacion debe estar empeorando, no revirtiendo ya
    long_trigger = (z < -entry_z) & (z_mom < 0)
    short_trigger = (z > entry_z) & (z_mom > 0)

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    z_mom_vals = z_mom.values
    long_trig_vals = long_trigger.values
    short_trig_vals = short_trigger.values

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi) or np.isnan(z_mom_vals[i]):
            continue

        if position == 0:
            if long_trig_vals[i]:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif short_trig_vals[i]:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if zi >= -exit_z or bars_in_pos >= max_bars:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if zi <= exit_z or bars_in_pos >= max_bars:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto