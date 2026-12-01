import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (4, 30, "int"),
    "f": (0.1, 0.9, "float"),
    "hold": (2, 10, "int"),
}


def indicators(df, k, f, hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Suelo de cierres: minimo de los cierres de las k barras ANTERIORES
    # (shift(1) excluye la barra actual, sin usar informacion futura).
    suelo_cierres = close.shift(1).rolling(window=k, min_periods=k).min()

    rng = (high - low)
    # Posicion relativa del cierre dentro del rango de la barra (0=minimo, 1=maximo)
    close_pos = (close - low) / rng.replace(0.0, np.nan)
    close_pos = close_pos.fillna(0.0)

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "suelo_cierres": suelo_cierres,
            "close_pos": close_pos,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k, f, hold):
    ind = indicators(df, k, f, hold)
    suelo = ind["suelo_cierres"]
    close_pos = ind["close_pos"]
    hour = ind["hour"]
    close = df["close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Condicion de entrada cruda: nuevo minimo de cierres de k barras,
    # pero la barra actual cierra fuera de su propio minimo (close_pos >= f),
    # y no se opera en la hora de broker 00.
    raw_entry = (close < suelo) & (close_pos >= f) & (hour != 0) & suelo.notna()

    position_open = False
    entry_idx = -1
    entry_suelo = np.nan
    pending_exit = False

    for i in range(n):
        if not position_open:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                position_open = True
                entry_idx = i
                entry_suelo = suelo.iloc[i]
                pending_exit = False
        else:
            bars_held = i - entry_idx
            should_exit = pending_exit

            if not should_exit:
                if bars_held >= hold:
                    should_exit = True
                elif (not np.isnan(entry_suelo)) and close.iloc[i] >= entry_suelo:
                    should_exit = True

            if should_exit:
                if hour.iloc[i] == 0 and i < n - 1:
                    # Desplazar la salida a la barra siguiente (hora 04)
                    pending_exit = True
                else:
                    exits.iloc[i] = True
                    position_open = False
                    entry_idx = -1
                    entry_suelo = np.nan
                    pending_exit = False

    return entries, exits