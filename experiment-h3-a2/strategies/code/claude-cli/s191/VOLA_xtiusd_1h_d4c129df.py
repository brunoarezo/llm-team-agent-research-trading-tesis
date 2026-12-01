import pandas as pd
import numpy as np

# Duración fija de la franja horaria de la sesión americana (horas). No se
# optimiza: la anchura de la sesión de NY es un hecho de calendario, no un
# parámetro de ajuste. Lo que sí se ajusta es dónde empieza (hora_ini),
# porque depende de la referencia horaria del proveedor de datos.
_VENTANA_H = 8
# Ventana fija (en barras) para la mediana de rango verdadero de referencia,
# tal y como especifica la idea ("últimas 50 barras").
_MEDIANA_TR_N = 50

PARAM_SPACE = {
    "rango_n": (8, 40, "int"),
    "exp_mult": (1.0, 3.0, "float"),
    "hora_ini": (6, 20, "int"),
    "act_mult": (0.8, 3.0, "float"),
    "hold_bars": (4, 30, "int"),
}


def indicators(df, rango_n, exp_mult, hora_ini, act_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # (1) Rango de referencia previo: máximo de los high de las últimas
    # rango_n barras EXCLUYENDO la actual.
    ref_range_high = high.rolling(rango_n, min_periods=rango_n).max().shift(1)

    # (2) Expansión: TR de la barra actual frente a la mediana de TR de las
    # últimas 50 barras PREVIAS (excluyendo la actual, para no comparar la
    # barra consigo misma).
    median_tr_prev = (
        true_range.rolling(_MEDIANA_TR_N, min_periods=_MEDIANA_TR_N)
        .median()
        .shift(1)
    )
    exp_ratio = true_range / median_tr_prev
    tr_threshold = median_tr_prev * exp_mult

    # (4) Actividad de tics: volumen actual frente a la media de las
    # últimas rango_n barras previas.
    mean_vol_prev = volume.rolling(rango_n, min_periods=rango_n).mean().shift(1)
    act_ratio = volume / mean_vol_prev
    act_threshold = mean_vol_prev * act_mult

    # (3) Filtro de franja horaria de sesión americana.
    hour = pd.Series(df.index.hour, index=df.index).astype(float)
    hours_since_start = (hour - hora_ini) % 24
    in_window = hours_since_start < _VENTANA_H
    # Barra de cierre de franja: la última barra dentro de la ventana.
    session_end = hours_since_start == (_VENTANA_H - 1)

    breakout_margin = close - ref_range_high

    out = pd.DataFrame(
        {
            "true_range": true_range,
            "ref_range_high": ref_range_high,
            "median_tr_prev": median_tr_prev,
            "exp_ratio": exp_ratio,
            "tr_threshold": tr_threshold,
            "mean_vol_prev": mean_vol_prev,
            "act_ratio": act_ratio,
            "act_threshold": act_threshold,
            "hour": hour,
            "in_window": in_window,
            "session_end": session_end,
            "breakout_margin": breakout_margin,
        },
        index=df.index,
    )
    return out


def generate_signals(df, rango_n, exp_mult, hora_ini, act_mult, hold_bars):
    ind = indicators(df, rango_n, exp_mult, hora_ini, act_mult, hold_bars)

    entry_raw = (
        (ind["exp_ratio"] >= exp_mult)
        & (ind["in_window"])
        & (ind["act_ratio"] >= act_mult)
        & (df["close"] > ind["ref_range_high"])
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    session_end_arr = ind["session_end"].to_numpy()
    entry_raw_arr = entry_raw.to_numpy()
    dates = df.index.date

    in_position = False
    entry_low = None
    entry_date = None
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_raw_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_low = lows[i]
                entry_date = dates[i]
                bars_held = 0
        else:
            bars_held += 1
            exit_now = False

            # (a) Invalidación: cierre por debajo del low de la barra de señal.
            if closes[i] < entry_low:
                exit_now = True

            # (b) Límite temporal en barras.
            if bars_held >= hold_bars:
                exit_now = True

            # (c) Cierre de la franja americana del día siguiente: la
            # posición nunca debe atravesar más de una sesión nocturna
            # completa. Se sale en el primer cierre de franja cuyo día de
            # calendario sea distinto al de la entrada (es decir, el cierre
            # de la franja del día siguiente, nunca el mismo día).
            if session_end_arr[i] and dates[i] != entry_date:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_low = None
                entry_date = None
                bars_held = 0

    return entries, exits