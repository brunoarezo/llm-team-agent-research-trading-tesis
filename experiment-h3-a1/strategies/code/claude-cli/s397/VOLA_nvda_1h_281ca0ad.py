import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_rango": (10, 100, "int"),
    "umbral_exp": (1.5, 3.5, "float"),
    "frac_recup": (0.3, 0.7, "float"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, ventana_rango, umbral_exp, frac_recup, hold_bars):
    rango = df["high"] - df["low"]
    media_rango = rango.rolling(ventana_rango, min_periods=ventana_rango).mean().shift(1)
    exp = rango / media_rango
    recup = (df["close"] - df["low"]) / rango.replace(0, np.nan)

    es_primera_barra = df.index.to_series().dt.date != df.index.to_series().dt.date.shift(1)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["media_rango"] = media_rango
    out["exp"] = exp
    out["recup"] = recup
    out["es_primera_barra"] = es_primera_barra.values
    return out


def generate_signals(df, ventana_rango, umbral_exp, frac_recup, hold_bars):
    ind = indicators(df, ventana_rango, umbral_exp, frac_recup, hold_bars)

    cond_exp = ind["exp"] > umbral_exp
    cond_recup = ind["recup"] > frac_recup
    cond_no_primera = ~ind["es_primera_barra"]

    entries = (cond_exp & cond_recup & cond_no_primera).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    high_arr = df["high"].values
    entry_idx = np.where(entries.values)[0]

    for idx in entry_idx:
        entry_high = high_arr[idx]
        exit_idx = min(idx + hold_bars, n - 1)
        hit_target = False
        for j in range(idx + 1, exit_idx + 1):
            if high_arr[j] > entry_high:
                exits.iloc[j] = True
                hit_target = True
                break
        if not hit_target:
            exits.iloc[exit_idx] = True

    return entries, exits