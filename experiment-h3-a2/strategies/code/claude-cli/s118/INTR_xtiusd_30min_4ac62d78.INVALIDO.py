import pandas as pd
import numpy as np

# Ventana horaria fija del arranque de la sesión americana (no se optimiza
# bar a bar, son horas fijas de calendario, en la referencia horaria del
# índice de los datos).
WINDOW_START_HOUR = 13   # inicio de la ventana de entrada (primeras barras USA)
WINDOW_END_HOUR = 16     # fin de la ventana de entrada
SESSION_END_HOUR = 21    # cierre de la sesión americana: salida forzosa

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "caida_atr": (0.3, 2.5, "float"),
    "expansion": (1.0, 3.0, "float"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, atr_n, caida_atr, expansion, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Línea base de volatilidad y de rango típico, calculada con información
    # previa a la barra actual (shift(1)) para no contaminar la referencia
    # con la propia barra anómala que se está evaluando.
    atr = tr.rolling(atr_n).mean().shift(1)
    rango_barra = high - low
    rango_medio = rango_barra.rolling(atr_n).mean().shift(1)

    # Expansión de rango de las últimas dos barras (incluye la actual).
    rango_2b = high.rolling(2).max() - low.rolling(2).min()

    # Posición del cierre dentro del rango de su propia barra.
    rango_no_cero = rango_barra.replace(0, np.nan)
    close_pos = (close - low) / rango_no_cero

    idx = df.index
    hour = pd.Index(idx).hour
    day = pd.Index(idx).normalize()
    is_window = pd.Series((hour >= WINDOW_START_HOUR) & (hour < WINDOW_END_HOUR), index=idx)

    # Precio de referencia: último cierre conocido antes de que arranque la
    # ventana americana de cada sesión (propagado hacia adelante solo con
    # información pasada -> sin fuga de datos futuros).
    pre_window_close = close.where(~is_window)
    pre_window_close = pre_window_close.groupby(day).ffill()

    ret_acum_ventana = (close - pre_window_close) / pre_window_close
    ret_acum_ventana = ret_acum_ventana.where(is_window)

    out = pd.DataFrame(
        {
            "atr": atr,
            "rango_medio": rango_medio,
            "rango_2b": rango_2b,
            "close_pos": close_pos,
            "ret_acum_ventana": ret_acum_ventana,
            "is_window": is_window.astype(float),
        },
        index=idx,
    )
    return out


def generate_signals(df, atr_n, caida_atr, expansion, hold_bars):
    ind = indicators(df, atr_n, caida_atr, expansion, hold_bars)

    cond_caida = ind["ret_acum_ventana"] < (-caida_atr * ind["atr"])
    cond_expansion = ind["rango_2b"] > (expansion * ind["rango_medio"])
    cond_absorcion = ind["close_pos"] >= (2.0 / 3.0)
    en_ventana = ind["is_window"] > 0.5

    raw_entry = (
        en_ventana
        & cond_caida.fillna(False)
        & cond_expansion.fillna(False)
        & cond_absorcion.fillna(False)
    )

    # Una sola entrada por sesión: solo se conserva la primera barra del día
    # que cumple todas las condiciones.
    day = pd.Index(df.index).normalize()
    day_series = pd.Series(day, index=df.index)
    cum_true = raw_entry.groupby(day_series).cumsum()
    entries_raw = raw_entry & (cum_true == 1)

    n = len(df)
    entries_arr = entries_raw.to_numpy()
    low_arr = df["low"].to_numpy()
    close_arr = df["close"].to_numpy()
    hour_arr = pd.Index(df.index).hour.to_numpy()
    day_arr = day.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    final_entries_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_low = np.nan
    entry_day = None
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            stop_hit = close_arr[i] < entry_low
            session_end = hour_arr[i] >= SESSION_END_HOUR
            time_hit = bars_held >= hold_bars
            day_change = day_arr[i] != entry_day
            if stop_hit or session_end or time_hit or day_change:
                exits_arr[i] = True
                in_position = False

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_low = low_arr[i]
            entry_day = day_arr[i]
            bars_held = 0
            final_entries_arr[i] = True

    entries = pd.Series(final_entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits