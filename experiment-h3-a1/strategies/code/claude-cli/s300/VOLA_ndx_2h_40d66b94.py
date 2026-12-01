import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 60, "int"),
    "k_range": (1.3, 3.5, "float"),
    "v_tics": (1.3, 3.5, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, n, k_range, v_tics, hold_max):
    rango = df["high"] - df["low"]
    mediana_rango = rango.rolling(window=n, min_periods=n).median().shift(1)
    mediana_vol = df["volume"].rolling(window=n, min_periods=n).median().shift(1)

    ratio_rango = rango / mediana_rango
    ratio_vol = df["volume"] / mediana_vol
    retorno_barra = df["close"] - df["open"]

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["mediana_rango"] = mediana_rango
    out["ratio_rango"] = ratio_rango
    out["mediana_vol"] = mediana_vol
    out["ratio_vol"] = ratio_vol
    out["retorno_barra"] = retorno_barra
    return out


def generate_signals(df, n, k_range, v_tics, hold_max):
    ind = indicators(df, n, k_range, v_tics, hold_max)

    condicion_pico = (
        (ind["ratio_rango"] > k_range)
        & (ind["ratio_vol"] > v_tics)
        & (ind["retorno_barra"] < 0)
    )

    entries = condicion_pico.fillna(False)

    n_bars = len(df)
    exits = pd.Series(False, index=df.index)
    high_vals = df["high"].values
    close_vals = df["close"].values
    entry_idx = np.where(entries.values)[0]

    for i in entry_idx:
        target_high = high_vals[i]
        limite = min(i + hold_max, n_bars - 1)
        salida_hecha = False
        for j in range(i + 1, limite + 1):
            if close_vals[j] > target_high:
                exits.iloc[j] = True
                salida_hecha = True
                break
        if not salida_hecha and limite < n_bars:
            exits.iloc[limite] = True

    return entries, exits