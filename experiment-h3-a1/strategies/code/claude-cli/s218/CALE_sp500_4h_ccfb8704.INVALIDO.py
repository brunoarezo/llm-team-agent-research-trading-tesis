import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Turn-of-week premium: compra en la última barra de 4h del viernes (la más
# próxima al cierre de la sesión americana de contado) y venta hold_bars
# barras después (dentro de la sesión del lunes), con stop dinámico basado en
# ATR calculado en el momento de la entrada.
#
# La detección de "última barra del viernes" es puramente de calendario
# (se basa en el índice de fechas, no en precios), por lo que no introduce
# sesgo de anticipación de precio: el hecho de que el viernes termine y
# empiece el fin de semana es información de calendario conocida de
# antemano, no información de mercado futura.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "hold_bars": (6, 24, "int"),     # barras de 4h desde la entrada hasta la salida programada
    "atr_n": (5, 30, "int"),         # ventana del ATR usado para el stop
    "stop_atr": (0.5, 5.0, "float"), # múltiplo de ATR para el stop de fin de semana
}


def _last_friday_bar_mask(df):
    """Marca la última barra de 4h de cada viernes calendario (una por semana)."""
    dow = df.index.dayofweek  # Monday=0 ... Friday=4, Saturday=5, Sunday=6
    is_friday = dow == 4

    # Día calendario de cada barra (solo usa el propio timestamp de la barra,
    # información ya disponible en el momento en que la barra cierra).
    day_key = df.index.normalize()
    day_series = pd.Series(day_key, index=df.index)

    # Última barra de cada día calendario (viernes incluido).
    is_last_bar_of_day = ~day_series.duplicated(keep="last")

    return is_friday & is_last_bar_of_day.values


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)  # shift hacia atrás: solo pasado, permitido

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, hold_bars, atr_n, stop_atr):
    atr = _atr(df, atr_n)
    atr_pct = atr / df["close"]

    entry_mask = _last_friday_bar_mask(df)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pct"] = atr_pct
    out["is_entry_friday"] = entry_mask.astype(float)
    # nivel de stop teórico si se entrara en cada barra (informativo/continuo)
    out["stop_level_if_entry"] = df["close"] - stop_atr * atr

    return out


def generate_signals(df, hold_bars, atr_n, stop_atr):
    ind = indicators(df, hold_bars, atr_n, stop_atr)

    n = len(df)
    close = df["close"].values
    atr_vals = ind["atr"].values
    entry_mask = ind["is_entry_friday"].values > 0.5

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_positions = np.flatnonzero(entry_mask)

    for pos in entry_positions:
        entries[pos] = True

        entry_price = close[pos]
        atr_entry = atr_vals[pos]

        target_exit = min(pos + hold_bars, n - 1)

        if np.isnan(atr_entry) or np.isnan(entry_price):
            stop_price = -np.inf
        else:
            stop_price = entry_price - stop_atr * atr_entry

        exit_pos = target_exit
        for j in range(pos + 1, target_exit + 1):
            if close[j] <= stop_price:
                exit_pos = j
                break

        exits[exit_pos] = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s