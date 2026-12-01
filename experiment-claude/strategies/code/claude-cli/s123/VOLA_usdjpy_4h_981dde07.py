import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_rango": (1.2, 3.0, "float"),
    "frac_cuerpo": (0.15, 0.60, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, n_atr, k_rango, frac_cuerpo, hold_bars):
    rango = df["high"] - df["low"]
    atr = rango.rolling(window=n_atr, min_periods=n_atr).mean()
    cuerpo = (df["close"] - df["open"]).abs()

    ratio_rango_atr = rango / atr
    ratio_cuerpo_rango = cuerpo / rango

    expansion = ratio_rango_atr > k_rango
    desplazamiento_nulo = ratio_cuerpo_rango < frac_cuerpo

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["atr"] = atr
    out["cuerpo"] = cuerpo
    out["ratio_rango_atr"] = ratio_rango_atr
    out["ratio_cuerpo_rango"] = ratio_cuerpo_rango
    out["expansion"] = expansion
    out["desplazamiento_nulo"] = desplazamiento_nulo
    return out


def generate_signals(df, n_atr, k_rango, frac_cuerpo, hold_bars):
    ind = indicators(df, n_atr, k_rango, frac_cuerpo, hold_bars)

    entradas = (ind["expansion"] & ind["desplazamiento_nulo"]).fillna(False)

    n = len(df)
    entry_idx = np.where(entradas.to_numpy())[0]
    high = df["high"].to_numpy()

    salidas = np.zeros(n, dtype=bool)

    for i in entry_idx:
        entry_high = high[i]
        limite_tiempo = min(i + hold_bars, n - 1)
        salida_asignada = False
        # Buscar salida anticipada por ruptura del high de la barra de entrada,
        # sin usar información de la propia barra de entrada (empieza en i+1).
        for j in range(i + 1, limite_tiempo + 1):
            if high[j] > entry_high:
                salidas[j] = True
                salida_asignada = True
                break
        if not salida_asignada:
            salidas[limite_tiempo] = True

    salidas = pd.Series(salidas, index=df.index)

    return entradas, salidas