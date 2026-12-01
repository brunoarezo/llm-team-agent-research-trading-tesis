import pandas as pd
import numpy as np

# Horas fijas de la sesión regular de EE. UU. para barras de 1h (no son
# parámetros libres: son una convención de calendario, no una regla de trading
# optimizable). La barra que ABRE a las 15:00 es la última barra regular
# (cubre 15:00-16:00, el cierre oficial). La barra que abre a las 9:00 es la
# primera barra de la sesión regular siguiente.
CLOSE_HOUR = 15
OPEN_HOUR = 9

PARAM_SPACE = {
    "tramo_bars": (1, 5, "int"),
    "umbral_pct": (0.2, 2.0, "float"),
    "vol_len": (10, 150, "int"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, tramo_bars, umbral_pct, vol_len, hold_bars):
    close = df["close"]
    volume = df["volume"]

    # Retorno (en %) de las últimas `tramo_bars` barras, solo con datos
    # pasados (shift positivo = hacia atrás en el tiempo).
    ret_tramo = (close - close.shift(tramo_bars)) / close.shift(tramo_bars) * 100.0

    # Mediana móvil causal del volumen (requiere ventana completa).
    vol_median = volume.rolling(vol_len, min_periods=vol_len).median()

    out = pd.DataFrame(
        {
            "ret_tramo_pct": ret_tramo,
            "vol_median": vol_median,
            "volume": volume,
        },
        index=df.index,
    )
    return out


def generate_signals(df, tramo_bars, umbral_pct, vol_len, hold_bars):
    ind = indicators(df, tramo_bars, umbral_pct, vol_len, hold_bars)

    hour = df.index.hour
    is_close_bar = hour == CLOSE_HOUR
    is_open_bar = hour == OPEN_HOUR

    weak_close = ind["ret_tramo_pct"] < -float(umbral_pct)
    high_vol = (ind["volume"] > ind["vol_median"]) & ind["vol_median"].notna()

    raw_entry = (is_close_bar & weak_close & high_vol).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    raw_entry_vals = raw_entry.to_numpy()
    is_open_vals = is_open_bar.to_numpy()

    in_position = False
    bars_held = 0

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            # Sale en la primera barra de apertura de la sesión siguiente,
            # o como tope tras `hold_bars` barras si eso aún no ocurrió.
            if is_open_vals[i] or bars_held >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits