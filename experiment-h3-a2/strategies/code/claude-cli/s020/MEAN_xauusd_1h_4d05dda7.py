import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (12, 20, "int"),
    "ventana_horas": (1, 4, "int"),
    "k_pos": (0.2, 0.6, "float"),
    "hold_bars": (1, 12, "int"),
}


def indicators(df, hora_ini, ventana_horas, k_pos, hold_bars):
    hour = df.index.hour
    en_ventana = (hour >= hora_ini) & (hour < (hora_ini + ventana_horas) % 24) if (hora_ini + ventana_horas) <= 24 else (
        (hour >= hora_ini) | (hour < (hora_ini + ventana_horas) - 24)
    )

    rango = (df["high"] - df["low"]).replace(0, np.nan)
    pos_en_rango = (df["close"] - df["low"]) / rango
    retorno_barra = (df["close"] - df["open"]) / df["open"]
    debilidad = pos_en_rango < k_pos

    out = pd.DataFrame(index=df.index)
    out["en_ventana"] = en_ventana.astype(float)
    out["pos_en_rango"] = pos_en_rango
    out["retorno_barra"] = retorno_barra
    out["debilidad"] = debilidad.astype(float)
    return out


def generate_signals(df, hora_ini, ventana_horas, k_pos, hold_bars):
    ind = indicators(df, hora_ini, ventana_horas, k_pos, hold_bars)

    en_ventana = ind["en_ventana"].astype(bool)
    debilidad = ind["debilidad"].astype(bool)
    retorno_neg = ind["retorno_barra"] < 0

    entries = (en_ventana & debilidad & retorno_neg).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    idx_pos = np.arange(n)
    entry_idx = idx_pos[entries.values]

    high_vals = df["high"].values
    close_vals = df["close"].values

    for i in entry_idx:
        objetivo = high_vals[i]
        limite = min(i + hold_bars, n - 1)
        salida_idx = None
        for j in range(i + 1, limite + 1):
            if close_vals[j] > objetivo:
                salida_idx = j
                break
        if salida_idx is None:
            salida_idx = limite
        exits.iloc[salida_idx] = True

    return entries, exits