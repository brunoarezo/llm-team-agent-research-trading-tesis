import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (50, 200, "int"),
    "vol_mult": (1.2, 3.0, "float"),
    "pos_thresh": (0.5, 0.95, "float"),
    "hold": (2, 10, "int"),
}

# Sesión de Londres aproximada en horas UTC (fija, no es parámetro libre:
# define el universo de barras elegibles, no un umbral continuo a optimizar).
LONDON_START_HOUR = 7
LONDON_END_HOUR = 16  # exclusivo


def indicators(df, vol_window, vol_mult, pos_thresh, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Media móvil de volumen de 'vol_window' barras, excluyendo la barra
    # en curso: se calcula sobre el volumen desplazado una barra hacia
    # atrás, así el valor en t solo usa información hasta t-1.
    vol_ma = volume.shift(1).rolling(vol_window).mean()
    vol_ratio = volume / vol_ma

    rng = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / rng

    hour = pd.Series(df.index.hour, index=df.index)
    in_london = ((hour >= LONDON_START_HOUR) & (hour < LONDON_END_HOUR)).astype(float)

    prev_close = close.shift(1)

    out = pd.DataFrame(
        {
            "vol_ratio": vol_ratio,
            "close_pos": close_pos,
            "in_london": in_london,
            "prev_close": prev_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_window, vol_mult, pos_thresh, hold):
    ind = indicators(df, vol_window, vol_mult, pos_thresh, hold)
    close = df["close"]
    low = df["low"]

    signal = (
        (ind["in_london"] > 0.5)
        & (ind["vol_ratio"] > vol_mult)
        & (ind["close_pos"] > pos_thresh)
        & (close > ind["prev_close"])
    ).fillna(False).to_numpy()

    n = len(df)
    close_vals = close.to_numpy()
    low_vals = low.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    signal_low = None
    exit_target_idx = None

    for i in range(n):
        if in_position:
            # Invalidación: el cierre perfora el low de la barra de señal,
            # o se alcanzó la barra número 'hold' desde la entrada.
            if close_vals[i] < signal_low or i >= exit_target_idx:
                exits_arr[i] = True
                in_position = False
                signal_low = None
                exit_target_idx = None
        else:
            if i < n - 1 and signal[i]:
                entry_idx = i + 1
                entries_arr[entry_idx] = True
                in_position = True
                signal_low = low_vals[i]
                exit_target_idx = min(entry_idx + hold, n - 1)

    # Si queda una posición abierta al final de la serie, se cierra en la
    # última barra disponible.
    if in_position:
        exits_arr[n - 1] = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits