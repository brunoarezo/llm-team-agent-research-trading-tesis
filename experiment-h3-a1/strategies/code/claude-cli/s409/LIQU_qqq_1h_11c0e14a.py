import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_mult": (1.2, 3.5, "float"),
    "ventana_rango": (8, 55, "int"),
    "recup_min": (0.4, 0.85, "float"),
    "vol_max_mult": (1.2, 3.8, "float"),
    "hold_max": (2, 10, "int"),
}


def indicators(df, rango_mult, ventana_rango, recup_min, vol_max_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = high - low

    # Medias de ventana_rango barras ANTERIORES a la actual (excluye la barra actual)
    rango_media_prev = rango.shift(1).rolling(ventana_rango).mean()
    vol_media_prev = volume.shift(1).rolling(ventana_rango).mean()
    low_min_prev = low.shift(1).rolling(ventana_rango).min()

    rango_ratio = rango / rango_media_prev
    vol_ratio = volume / vol_media_prev

    # cierre recuperado dentro del rango de la barra
    recup = (close - low) / rango.replace(0, np.nan)

    # condición: low de la barra actual es el mínimo frente a las ventana_rango barras previas
    es_minimo = low <= low_min_prev

    es_rango_extremo = rango_ratio > rango_mult
    es_cierre_recuperado = recup > recup_min
    no_cascada = vol_ratio <= vol_max_mult

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_media_prev"] = rango_media_prev
    out["rango_ratio"] = rango_ratio
    out["vol_media_prev"] = vol_media_prev
    out["vol_ratio"] = vol_ratio
    out["low_min_prev"] = low_min_prev
    out["recup"] = recup
    out["es_minimo"] = es_minimo
    out["es_rango_extremo"] = es_rango_extremo
    out["es_cierre_recuperado"] = es_cierre_recuperado
    out["no_cascada"] = no_cascada
    out["setup_barra"] = (
        es_rango_extremo & es_minimo & es_cierre_recuperado & no_cascada
    )

    return out


def generate_signals(df, rango_mult, ventana_rango, recup_min, vol_max_mult, hold_max):
    ind = indicators(df, rango_mult, ventana_rango, recup_min, vol_max_mult, hold_max)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    setup = ind["setup_barra"].fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_idx = -1
    ref_high = np.nan
    ref_low = np.nan

    for i in range(n):
        if not in_pos:
            # La señal de setup se evalúa con la barra ya cerrada en i-1 (setup.iloc[i-1]
            # ya está construido a partir de datos hasta i-1 inclusive gracias a shift(1)
            # en indicators). Para entrar en la barra i usamos setup confirmado en i-1,
            # evitando usar información de la barra i (todavía no cerrada al momento de
            # decidir) y evitando look-ahead.
            if i >= 1 and setup.iloc[i - 1]:
                entries.iloc[i] = True
                in_pos = True
                entry_idx = i
                ref_high = high.iloc[i - 1]
                ref_low = low.iloc[i - 1]
        else:
            bars_held = i - entry_idx
            cond_a = close.iloc[i] > ref_high
            cond_b = bars_held >= hold_max
            cond_c = close.iloc[i] < ref_low
            if cond_a or cond_b or cond_c:
                exits.iloc[i] = True
                in_pos = False
                entry_idx = -1
                ref_high = np.nan
                ref_low = np.nan

    return entries, exits