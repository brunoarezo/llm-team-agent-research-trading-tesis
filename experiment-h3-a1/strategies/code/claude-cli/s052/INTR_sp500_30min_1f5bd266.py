import pandas as pd
import numpy as np
import math

# --- Constantes estructurales (no son parámetros libres del modelo) ---
# Apertura aproximada del contado de EE.UU. (hora UTC, hora estándar). Se usa
# solo para forzar el cierre de la posición antes de la sesión de contado del
# día siguiente, tal como exige la tesis; no afecta la forma de la señal de
# entrada ni es un grado de libertad de optimización.
_CASH_OPEN_HOUR = 13
_CASH_OPEN_MINUTE = 30
# Relación fija entre el stop y el take-profit (en unidades de ATR). El stop
# queda definido como múltiplo del propio tp_atr para no añadir un sexto
# parámetro libre; sigue siendo un parámetro efectivo porque tp_atr mueve
# ambos niveles.
_STOP_TP_RATIO = 2.0

PARAM_SPACE = {
    "push_bars": (2, 8, "int"),     # nº de barras de 30min que arman el desplazamiento de cierre
    "atr_n": (5, 30, "int"),        # periodo del ATR de 30min usado para normalizar y para TP/SL
    "p_in": (0.5, 3.0, "float"),    # umbral de desplazamiento (en ATR) para disparar la entrada
    "hold_bars": (2, 10, "int"),    # nº máximo de barras de 30min que se mantiene la posición
    "tp_atr": (0.5, 3.0, "float"),  # objetivo de recuperación (en ATR) desde el precio de entrada
}


def _atr(df, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, push_bars, atr_n, p_in, hold_bars, tp_atr):
    close = df["close"]
    atr = _atr(df, atr_n)
    # Desplazamiento de cierre: retorno (en precio) de las últimas push_bars
    # barras, solo con información pasada (shift positivo).
    disp = close - close.shift(push_bars)
    p = disp / atr

    close_bar_mask = (df.index.hour == 21) & (df.index.minute == 0)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["push_disp"] = disp
    out["p"] = p
    out["is_close_bar"] = close_bar_mask
    return out


def generate_signals(df, push_bars, atr_n, p_in, hold_bars, tp_atr):
    close = df["close"]
    ind = indicators(df, push_bars, atr_n, p_in, hold_bars, tp_atr)
    atr = ind["atr"]
    p = ind["p"]
    close_bar_mask = ind["is_close_bar"]

    # Señal cruda evaluada EN la barra de cierre de contado (21:00 UTC).
    entry_raw = close_bar_mask & (p < -p_in)
    entry_raw = entry_raw.fillna(False)

    # La entrada real se ejecuta en la primera barra POSTERIOR al cierre de
    # contado: desplazamos una barra hacia adelante (solo pasado -> presente).
    entries = entry_raw.shift(1, fill_value=False)

    n = len(df)
    close_vals = close.values
    atr_vals = atr.values
    idx = df.index
    exits = pd.Series(False, index=df.index)

    entry_positions = np.where(entries.values)[0]

    for i in entry_positions:
        entry_price = close_vals[i]
        atr_at_entry = atr_vals[i]
        if not np.isfinite(entry_price) or not np.isfinite(atr_at_entry):
            continue

        tp_level = entry_price + tp_atr * atr_at_entry
        sl_level = entry_price - (_STOP_TP_RATIO * tp_atr) * atr_at_entry
        entry_date = idx[i].date()

        max_j = min(i + hold_bars, n - 1)
        exit_i = None

        for j in range(i + 1, max_j + 1):
            t = idx[j]
            # Cierre obligatorio antes de la apertura de contado del día
            # siguiente, para no arrastrar riesgo de hueco.
            if t.date() != entry_date and (t.hour, t.minute) >= (_CASH_OPEN_HOUR, _CASH_OPEN_MINUTE):
                exit_i = j
                break
            c = close_vals[j]
            if not np.isfinite(c):
                continue
            if c >= tp_level or c <= sl_level:
                exit_i = j
                break

        if exit_i is None:
            exit_i = max_j

        exits.iloc[exit_i] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits