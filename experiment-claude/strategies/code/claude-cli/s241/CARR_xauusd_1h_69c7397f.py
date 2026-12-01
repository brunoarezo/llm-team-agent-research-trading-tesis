import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (18, 23, "int"),
    "act_n": (2, 12, "int"),
    "act_mult": (0.4, 1.2, "float"),
    "hold_bars": (4, 12, "int"),
}


def indicators(df, hora_entrada, act_n, act_mult, hold_bars):
    volumen = df["volume"]

    actividad = volumen.rolling(window=act_n, min_periods=act_n).sum()
    mediana_100 = actividad.rolling(window=100, min_periods=20).median()
    umbral_actividad = mediana_100 * act_mult

    hora = df.index.hour
    es_hora_entrada = pd.Series(hora == hora_entrada, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["actividad"] = actividad
    out["mediana_100"] = mediana_100
    out["umbral_actividad"] = umbral_actividad
    out["es_hora_entrada"] = es_hora_entrada.astype(float)
    return out


def generate_signals(df, hora_entrada, act_n, act_mult, hold_bars):
    ind = indicators(df, hora_entrada, act_n, act_mult, hold_bars)

    actividad_contenida = ind["actividad"] < ind["umbral_actividad"]
    es_hora_entrada = ind["es_hora_entrada"] > 0.5

    entries = (es_hora_entrada & actividad_contenida).fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exits = np.zeros(n, dtype=bool)
    exit_positions = entry_idx + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits[exit_positions] = True
    exits = pd.Series(exits, index=df.index)

    return entries, exits