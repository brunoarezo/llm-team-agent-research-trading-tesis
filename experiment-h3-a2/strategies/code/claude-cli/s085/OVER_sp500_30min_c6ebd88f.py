import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "sma_regime": (10, 100, "int"),
    "regime_buffer": (-0.02, 0.02, "float"),
    "hold_max": (2, 20, "int"),
    "entry_bar_offset": (0, 3, "int"),
}


def indicators(df, sma_regime, regime_buffer, hold_max, entry_bar_offset):
    """
    Valores continuos usados para decidir la entrada:
      - sma: media móvil simple del cierre (solo barras cerradas, incluida la actual).
      - threshold: sma ajustada por un buffer porcentual (regime_buffer).
      - spread: close - threshold. Positivo => régimen alcista, se permite
        cobrar la prima overnight.
    """
    close = df["close"]

    sma = close.rolling(window=int(sma_regime), min_periods=int(sma_regime)).mean()
    threshold = sma * (1.0 + regime_buffer)
    spread = close - threshold

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["threshold"] = threshold
    out["spread"] = spread
    return out


def generate_signals(df, sma_regime, regime_buffer, hold_max, entry_bar_offset):
    ind = indicators(df, sma_regime, regime_buffer, hold_max, entry_bar_offset)

    idx = df.index
    hours = idx.hour.values
    minutes = idx.minute.values
    n = len(df)

    # Barra de entrada: última barra de 30min completamente cerrada antes del
    # cierre de contado (16:00 ET). La barra que empieza a las 15:30 cubre
    # 15:30-16:00 y es la última cerrada antes del cierre.
    # entry_bar_offset permite desplazarse a barras anteriores del mismo día
    # (en pasos de 30min) para testear sensibilidad al momento de entrada.
    base_minutes = 15 * 60 + 30
    entry_minutes = base_minutes - int(entry_bar_offset) * 30
    entry_minutes = max(entry_minutes, 0)
    entry_hour, entry_minute = divmod(entry_minutes, 60)

    is_entry_time = (hours == entry_hour) & (minutes == entry_minute)
    # Barra de salida: primera barra de 30min tras la apertura de contado
    # (09:30 ET) del siguiente día hábil, es decir cuando se materializa el gap.
    is_open_time = (hours == 9) & (minutes == 30)

    regime_ok = (ind["spread"] > 0).values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            # Salida normal en la reapertura, o salida forzosa por tiempo si
            # tras hold_max barras aún no llegó la reapertura (p.ej. festivo
            # que dejó datos incompletos).
            if is_open_time[i] or bars_held >= int(hold_max):
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if is_entry_time[i] and regime_ok[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries_s = pd.Series(entries, index=idx)
    exits_s = pd.Series(exits, index=idx)
    return entries_s, exits_s