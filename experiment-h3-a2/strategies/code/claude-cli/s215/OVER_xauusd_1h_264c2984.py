import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (17, 22, "int"),
    "n_rango": (10, 60, "int"),
    "hold_bars": (6, 16, "int"),
}


def indicators(df, hora_cierre, n_rango, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low
    hora = df.index.hour

    es_hora_cierre = pd.Series(hora == hora_cierre, index=df.index)

    # Mediana del rango de las ultimas n_rango barras a esa misma hora del dia.
    # Se calcula sobre la serie completa de rango pero solo tiene sentido
    # compararla en las barras que coinciden con hora_cierre; usamos un
    # rolling causal (min_periods=n_rango) para no mirar al futuro.
    mediana_rango_hist = rango.rolling(window=n_rango, min_periods=n_rango).median()

    punto_medio = (high + low) / 2.0
    cierre_sobre_medio = close - punto_medio

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["mediana_rango_hist"] = mediana_rango_hist
    out["punto_medio"] = punto_medio
    out["cierre_sobre_medio"] = cierre_sobre_medio
    out["es_hora_cierre"] = es_hora_cierre.astype(float)
    return out


def generate_signals(df, hora_cierre, n_rango, hold_bars):
    ind = indicators(df, hora_cierre, n_rango, hold_bars)

    es_hora_cierre = ind["es_hora_cierre"] > 0.5
    rango_ordenado = ind["rango"] < ind["mediana_rango_hist"]
    cierre_fuerte = ind["cierre_sobre_medio"] > 0.0

    entries = es_hora_cierre & rango_ordenado & cierre_fuerte
    entries = entries.fillna(False)

    n = len(df)
    idx_pos = np.arange(n)
    entry_positions = idx_pos[entries.values]
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]

    exits = np.zeros(n, dtype=bool)
    exits[exit_positions] = True
    exits = pd.Series(exits, index=df.index)

    return entries, exits