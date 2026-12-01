import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (0.5, 3.0, "float"),
    "n_vol": (10, 60, "int"),
    "hold_bars": (1, 6, "int"),
    "night_bars": (2, 10, "int"),
    "min_hour": (7, 10, "int"),
}


def _session_hour(df):
    return df.index.hour


def indicators(df, k, n_vol, hold_bars, night_bars, min_hour):
    hour = _session_hour(df)

    # Marca de "primera barra de la sesión europea": la primera barra del día
    # cuya hora sea >= min_hour, comparada con la barra anterior del mismo día.
    day = pd.Series(df.index.date, index=df.index)
    is_new_day = day != day.shift(1)
    is_at_or_after_open = hour >= min_hour
    # primera barra >= min_hour dentro de cada día
    is_open_bar = is_at_or_after_open & (
        (~is_at_or_after_open.shift(1).fillna(False)) | is_new_day
    )

    close = df["close"]

    # Retorno "nocturno" ya cerrado: desde el cierre de hace night_bars barras
    # hasta el cierre de la barra anterior a la actual (todo con .shift(1),
    # ninguna referencia a la barra en curso ni al futuro).
    prev_close = close.shift(1)
    ref_close = close.shift(1 + night_bars)
    night_ret = np.log(prev_close / ref_close)

    # Volatilidad histórica de ese retorno nocturno, calculada solo con
    # información pasada: se excluye la observación actual del cálculo
    # (shift(1) antes del rolling) para que threshold en la barra t dependa
    # únicamente de datos anteriores a t.
    night_vol = night_ret.shift(1).rolling(window=n_vol, min_periods=n_vol).std()

    threshold = k * night_vol

    out = pd.DataFrame(
        {
            "night_ret": night_ret,
            "night_vol": night_vol,
            "threshold": threshold,
            "is_open_bar": is_open_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, k, n_vol, hold_bars, night_bars, min_hour):
    ind = indicators(df, k, n_vol, hold_bars, night_bars, min_hour)

    is_open_bar = ind["is_open_bar"].astype(bool)
    night_ret = ind["night_ret"]
    threshold = ind["threshold"]

    condition = (night_ret > threshold) & night_ret.notna() & threshold.notna()

    entries = is_open_bar & condition
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    low = df["low"]

    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        entry_low = low.iloc[i]
        target = min(i + hold_bars, n - 1)
        exit_pos = target
        # Salida anticipada si el precio cae por debajo del mínimo de la
        # barra de entrada, evaluada solo con barras ya cerradas tras la
        # entrada (desde i+1 hasta target inclusive).
        for j in range(i + 1, target + 1):
            if low.iloc[j] < entry_low:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits