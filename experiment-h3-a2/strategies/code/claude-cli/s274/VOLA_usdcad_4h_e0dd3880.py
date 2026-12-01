import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (5, 30, "int"),
    "ventana_pct": (40, 200, "float"),
    "pct_bajo": (5.0, 35.0, "float"),
    "k_exp": (1.2, 3.0, "float"),
    "max_hold": (3, 30, "int"),
}


def indicators(df, n_rango, ventana_pct, pct_bajo, k_exp, max_hold):
    n_rango = int(n_rango)
    ventana_pct = int(ventana_pct)
    max_hold = int(max_hold)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango_barra = high - low
    rango_medio = rango_barra.rolling(n_rango).mean()

    umbral_bajo = rango_medio.rolling(ventana_pct).apply(
        lambda x: np.nanpercentile(x, pct_bajo), raw=True
    )

    rango_barra_safe = rango_barra.replace(0, np.nan)
    posicion_cierre = (close - low) / rango_barra_safe

    out = pd.DataFrame(index=df.index)
    out["rango_barra"] = rango_barra
    out["rango_medio"] = rango_medio
    out["umbral_bajo"] = umbral_bajo
    out["posicion_cierre"] = posicion_cierre
    out["expansion_umbral"] = rango_medio * k_exp
    return out


def generate_signals(df, n_rango, ventana_pct, pct_bajo, k_exp, max_hold):
    n_rango = int(n_rango)
    ventana_pct = int(ventana_pct)
    max_hold = int(max_hold)

    ind = indicators(df, n_rango, ventana_pct, pct_bajo, k_exp, max_hold)

    compresion = ind["rango_medio"] < ind["umbral_bajo"]
    sesgo_alcista = ind["posicion_cierre"] > 0.5

    entries = (compresion & sesgo_alcista).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    rango_barra = ind["rango_barra"].to_numpy()
    umbral_exp = ind["expansion_umbral"].to_numpy()

    for i in entry_idx:
        limite = min(i + max_hold, n - 1)
        salida_hecha = False
        for j in range(i + 1, limite + 1):
            if not np.isnan(umbral_exp[i]) and rango_barra[j] > umbral_exp[i]:
                exits.iloc[j] = True
                salida_hecha = True
                break
        if not salida_hecha and limite > i:
            exits.iloc[limite] = True

    return entries, exits