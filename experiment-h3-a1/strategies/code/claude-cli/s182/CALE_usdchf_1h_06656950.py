import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (10, 22, "int"),   # hora (índice) de la barra de entrada del viernes
    "hora_salida": (0, 14, "int"),     # hora (índice) de la barra de salida del lunes
    "ventana_h": (2, 12, "int"),       # ventana en horas para medir el movimiento del viernes por la tarde
    "desp_min": (0.3, 3.0, "float"),   # múltiplo del ATR que debe superar el movimiento para validar la señal
    "atr_n": (5, 30, "int"),           # periodo del ATR
}

# Nº máximo de barras que se mantiene la posición si el lunes festivo no
# ofrece la barra de hora_salida. No es un parámetro libre: es una red de
# seguridad fija para evitar posiciones colgadas indefinidamente.
_HOLD_MAX_BARS = 96


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, hora_entrada, hora_salida, ventana_h, desp_min, atr_n):
    close = df["close"]

    true_range = _true_range(df)
    atr = true_range.rolling(atr_n, min_periods=atr_n).mean()

    # Cierre de referencia: ventana_h barras (horas) atrás, sin usar futuro.
    ref_close = close.shift(ventana_h)
    move = close - ref_close  # negativo = usdchf cayó = franco se apreció
    threshold = -desp_min * atr

    idx = df.index
    is_friday_entry_hour = (idx.dayofweek == 4) & (idx.hour == hora_entrada)
    is_monday_exit_hour = (idx.dayofweek == 0) & (idx.hour == hora_salida)

    out = pd.DataFrame(
        {
            "true_range": true_range,
            "atr": atr,
            "ref_close": ref_close,
            "move": move,
            "threshold": threshold,
            "is_friday_entry_hour": is_friday_entry_hour.astype(float),
            "is_monday_exit_hour": is_monday_exit_hour.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, hora_salida, ventana_h, desp_min, atr_n):
    ind = indicators(df, hora_entrada, hora_salida, ventana_h, desp_min, atr_n)

    valid = ind["atr"].notna() & ind["ref_close"].notna()

    # Entrada: viernes a hora_entrada, con apreciación previa del franco
    # (usdchf ha caído más de desp_min * ATR en la ventana previa).
    entries = (
        (ind["is_friday_entry_hour"] > 0)
        & (ind["move"] < ind["threshold"])
        & valid
    ).fillna(False)

    # Salida "natural": lunes siguiente a hora_salida.
    time_exit = (ind["is_monday_exit_hour"] > 0)

    # Salida de respaldo: si el lunes es festivo y no existe la barra de
    # hora_salida, cerrar tras _HOLD_MAX_BARS barras desde la entrada.
    n = len(df)
    positions = np.arange(n)
    entry_positions = np.where(entries.values, positions, np.nan)
    last_entry_pos = pd.Series(entry_positions, index=df.index).ffill()
    has_open_ref = last_entry_pos.notna()
    bars_since_entry = positions - last_entry_pos.values
    hold_exit = has_open_ref & (bars_since_entry >= _HOLD_MAX_BARS)

    exits = (time_exit | hold_exit).fillna(False)

    entries = entries.astype(bool)
    exits = pd.Series(exits, index=df.index).astype(bool)

    return entries, exits