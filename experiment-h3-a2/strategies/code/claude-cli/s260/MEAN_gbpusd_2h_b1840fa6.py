import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_rango": (10, 50, "int"),
    "frac_mecha": (0.35, 0.75, "float"),
    "hold_max": (3, 20, "int"),
    "objetivo_frac": (0.3, 0.9, "float"),
}


def indicators(df, n_rango, frac_mecha, hold_max, objetivo_frac):
    low = df["low"]
    high = df["high"]
    open_ = df["open"]
    close = df["close"]

    # minimo y maximo de las n_rango barras cerradas ANTERIORES (excluye barra actual)
    min_previo = low.shift(1).rolling(window=n_rango, min_periods=n_rango).min()
    max_previo = high.shift(1).rolling(window=n_rango, min_periods=n_rango).max()
    punto_medio = (min_previo + max_previo) / 2.0

    rango_barra = (high - low).replace(0, np.nan)
    cuerpo_min = pd.concat([open_, close], axis=1).min(axis=1)
    mecha_inferior = cuerpo_min - low
    frac_mecha_inferior = (mecha_inferior / rango_barra).clip(lower=0, upper=1)

    barrido = (low < min_previo) & (close > min_previo)

    out = pd.DataFrame({
        "min_previo": min_previo,
        "max_previo": max_previo,
        "punto_medio": punto_medio,
        "frac_mecha_inferior": frac_mecha_inferior,
        "barrido": barrido.astype(float),
    }, index=df.index)
    return out


def generate_signals(df, n_rango, frac_mecha, hold_max, objetivo_frac):
    ind = indicators(df, n_rango, frac_mecha, hold_max, objetivo_frac)

    entries = (ind["barrido"] == 1.0) & (ind["frac_mecha_inferior"] >= frac_mecha)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = df["close"].values
    low = df["low"].values
    punto_medio = ind["punto_medio"].values
    entries_arr = entries.values

    in_pos = False
    entry_idx = -1
    entry_low = np.nan
    objetivo = np.nan

    for i in range(n):
        if in_pos:
            barras_en_pos = i - entry_idx
            stop_hit = close[i] < entry_low
            target_hit = (not np.isnan(objetivo)) and (close[i] >= objetivo)
            time_hit = barras_en_pos >= hold_max
            if stop_hit or target_hit or time_hit:
                exits.iloc[i] = True
                in_pos = False
                entry_idx = -1
                entry_low = np.nan
                objetivo = np.nan
                # permitir nueva entrada en la misma barra de salida si señal activa
                if entries_arr[i]:
                    in_pos = True
                    entry_idx = i
                    entry_low = low[i]
                    pm = punto_medio[i]
                    if not np.isnan(pm):
                        objetivo = entry_low + objetivo_frac * (pm - entry_low)
                    else:
                        objetivo = np.nan
        else:
            if entries_arr[i]:
                in_pos = True
                entry_idx = i
                entry_low = low[i]
                pm = punto_medio[i]
                if not np.isnan(pm):
                    objetivo = entry_low + objetivo_frac * (pm - entry_low)
                else:
                    objetivo = np.nan

    return entries, exits