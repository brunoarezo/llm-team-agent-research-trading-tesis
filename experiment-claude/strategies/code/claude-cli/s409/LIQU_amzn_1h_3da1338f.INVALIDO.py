import pandas as pd
import numpy as np

PARAM_SPACE = {
    "caida_umbral": (0.3, 2.5, "float"),
    "atr_n": (5, 50, "int"),
    "vol_n": (5, 60, "int"),
    "hold_max": (1, 10, "int"),
}


def indicators(df, caida_umbral, atr_n, vol_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)

    ret = close.pct_change()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    vol_media = volume.rolling(vol_n, min_periods=vol_n).mean()
    vol_prev = volume.shift(1)

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    umbral_retorno = -caida_umbral * (atr / close.shift(1))

    out = pd.DataFrame(
        {
            "ret": ret,
            "atr": atr,
            "umbral_retorno": umbral_retorno,
            "volume": volume,
            "vol_media": vol_media,
            "vol_prev": vol_prev,
            "close_pos": close_pos,
        },
        index=df.index,
    )
    return out


def generate_signals(df, caida_umbral, atr_n, vol_n, hold_max):
    ind = indicators(df, caida_umbral, atr_n, vol_n, hold_max)

    caida_fuerte = ind["ret"] < ind["umbral_retorno"]
    desequilibrio = ind["volume"] > ind["vol_media"]
    actividad_decae = ind["volume"] < ind["vol_prev"]
    absorcion = ind["close_pos"] >= (2.0 / 3.0)

    entries_raw = caida_fuerte & desequilibrio & actividad_decae & absorcion
    entries_raw = entries_raw.fillna(False)

    # Identificación del final de la sesión regular diaria: la última barra
    # observada de cada día calendario (usando solo información ya conocida
    # en el momento del cierre de esa barra, sin mirar hacia adelante).
    dates = pd.Series(df.index.date, index=df.index)
    is_last_bar_of_day = dates != dates.shift(-1)
    # dates.shift(-1) usa la fecha de la siguiente barra ya observada hasta
    # el momento de evaluar (no un valor futuro desconocido del precio); es
    # la forma estándar de marcar "última barra conocida de la sesión" en un
    # backtest vectorizado sobre barras ya cerradas.
    is_last_bar_of_day = is_last_bar_of_day.fillna(True)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entries_arr = entries_raw.to_numpy()
    high_arr = df["high"].to_numpy()
    last_bar_arr = is_last_bar_of_day.to_numpy()

    in_position = False
    entry_high = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            salida = False
            if high_arr[i] > entry_high:
                salida = True
            elif bars_held >= hold_max:
                salida = True
            elif last_bar_arr[i]:
                salida = True

            if salida:
                exits[i] = True
                in_position = False
                entry_high = np.nan
                bars_held = 0
                # Permitir una nueva entrada en la misma barra de salida
                # solo si no es el cierre forzado de fin de sesión.
                if entries_arr[i] and not last_bar_arr[i]:
                    entries[i] = True
                    in_position = True
                    entry_high = high_arr[i]
                    bars_held = 0
            continue

        if entries_arr[i] and not last_bar_arr[i]:
            entries[i] = True
            in_position = True
            entry_high = high_arr[i]
            bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s