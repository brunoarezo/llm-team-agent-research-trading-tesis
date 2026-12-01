import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_caida": (3, 20, "int"),      # barras atras para medir la caida acumulada
    "entry_k": (1.0, 3.0, "float"), # caida minima exigida, en múltiplos de ATR
    "n_larga": (100, 500, "int"),   # media movil larga: filtro de régimen alcista
    "exit_k": (0.3, 2.0, "float"),  # recuperación exigida desde el cierre de entrada, en múltiplos de ATR
    "hold_max": (5, 40, "int"),     # barras máximas en la posición
}


def indicators(df, n_caida, entry_k, n_larga, exit_k, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_period = 14  # constante fija, no es parámetro libre
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    drop_move = close - close.shift(n_caida)
    drop_norm = drop_move / atr

    long_ma = close.rolling(n_larga, min_periods=n_larga).mean()

    n_corta = max(3, n_larga // 20)  # derivado de n_larga, no es parámetro libre nuevo
    short_ma = close.rolling(n_corta, min_periods=n_corta).mean()

    hour = pd.Series(df.index.hour, index=df.index, dtype="float64")

    out = pd.DataFrame(
        {
            "atr": atr,
            "drop_norm": drop_norm,
            "long_ma": long_ma,
            "short_ma": short_ma,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_caida, entry_k, n_larga, exit_k, hold_max):
    ind = indicators(df, n_caida, entry_k, n_larga, exit_k, hold_max)
    close = df["close"]

    # Ventana horaria: segunda mitad de la sesión de EE.UU. (últimas ~4h antes
    # del cierre del contado a las 16:00 ET), asumiendo timestamps de cierre
    # de barra en hora del este.
    session_hours = [13, 14, 15, 16]

    raw_entry = (
        (ind["drop_norm"] < -entry_k)
        & (close > ind["long_ma"])
        & (ind["hour"].isin(session_hours))
    )
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    atr_vals = ind["atr"].values
    short_ma_vals = ind["short_ma"].values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_close = np.nan
    entry_atr = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            cond_a = (not np.isnan(entry_atr)) and (
                close_vals[i] > entry_close + exit_k * entry_atr
            )
            cond_b = (not np.isnan(short_ma_vals[i])) and (
                close_vals[i] > short_ma_vals[i]
            )
            cond_c = bars_held >= hold_max
            if cond_a or cond_b or cond_c:
                exits.iloc[i] = True
                in_position = False
                entry_close = np.nan
                entry_atr = np.nan
                bars_held = 0
        else:
            if raw_entry_vals[i] and not np.isnan(atr_vals[i]):
                entries.iloc[i] = True
                in_position = True
                entry_close = close_vals[i]
                entry_atr = atr_vals[i]
                bars_held = 0

    return entries, exits