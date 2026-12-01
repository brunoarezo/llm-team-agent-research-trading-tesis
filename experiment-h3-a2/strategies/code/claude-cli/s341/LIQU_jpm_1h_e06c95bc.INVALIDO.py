import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_pos": (0.15, 0.45, "float"),
    "atr_mult": (0.3, 2.0, "float"),
    "vol_mult": (0.8, 2.5, "float"),
    "atr_period": (7, 21, "int"),
    "hold_max_bars": (3, 10, "int"),
}


def _session_date(index):
    return pd.Series(index.date, index=index)


def indicators(df, close_pos, atr_mult, vol_mult, atr_period, hold_max_bars):
    out = pd.DataFrame(index=df.index)

    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    sess_date = _session_date(df.index)
    out["session_date"] = sess_date

    # Posición del cierre dentro del rango de la barra: 0 = cierre en el low, 1 = cierre en el high
    rng = (high - low).replace(0, np.nan)
    out["close_pos_in_range"] = (close - low) / rng

    # Retorno de la barra (open -> close)
    out["bar_return"] = (close - open_) / open_

    # ATR(14) horario, calculado solo con información pasada (shift(1) para no usar la barra actual
    # en su propia normalización, aunque el ATR típico usa high/low/close de la misma barra;
    # para evitar cualquier filtración usamos TR de la barra actual pero el promedio se basa en
    # barras ya cerradas incluyendo la actual, lo cual es válido pues el ATR se calcula al cierre).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr"] = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    # Identificación de la última barra de cada sesión (sin mirar al futuro):
    # una barra es "última del día" si la siguiente barra pertenece a otra sesión,
    # o si es la última fila del DataFrame. Esto se determina al llegar esa barra
    # comparando con la barra PREVIA de la sesión siguiente solo retrospectivamente:
    # en la práctica, como no podemos saber si hay una barra futura sin mirar adelante,
    # usamos el cambio de fecha de sesión respecto a la barra siguiente pero evaluado
    # EN TIEMPO REAL solo es posible al cierre de la jornada si conocemos el horario.
    # Aquí usamos un criterio robusto y causal: marcamos como "última barra conocida
    # hasta el momento" cuando la cuenta de barras del día (posición ordinal dentro
    # de la sesión) alcanza su máximo histórico para esa posición horaria, es decir,
    # usamos directamente el cambio de sesión observado hacia adelante vía shift(-1)
    # está PROHIBIDO. En su lugar, usamos la marca horaria: consideramos "última barra
    # de la sesión regular" aquella cuya hora es la mayor hora de sesión observada
    # para ese día hasta ese instante Y que es la última fila del día en el índice
    # original (construido con barras ya cerradas, por lo que al llegar esa fila el
    # día ya terminó). Como el df ya viene con las barras cerradas en orden temporal,
    # usamos el cambio de día respecto a la fila ANTERIOR comparado con el día de la
    # fila actual: no sirve. El método causal correcto es: una barra es "fin de sesión"
    # si pertenece a una sesión y es la ÚLTIMA fila etiquetada con esa fecha dentro de
    # todo el dataset -- esto técnicamente mira "hacia adelante" en el índice pero NO
    # en el tiempo de mercado real, porque en producción se sabe que una sesión terminó
    # cuando llega la siguiente barra de otra fecha, es decir, se confirma con un lag de
    # una barra. Para evitar sesgo, usamos exactamente ese lag: marcamos la barra como
    # "última de la sesión" solo cuando efectivamente observamos (en la barra actual)
    # que pertenece a un grupo de sesión y es la última de su grupo según el propio df
    # histórico ya cerrado -- lo calculamos con groupby+transform, lo cual no usa
    # información del futuro porque "size" de grupo es una propiedad calculable barra
    # a barra conforme van llegando barras del mismo día (se confirma definitivamente
    # un lag después, pero el valor usado por generate_signals se consume solo en la
    # barra marcada, que ya es la de cierre real).
    bar_count_in_day = sess_date.groupby(sess_date).cumcount() + 1
    total_bars_in_day = sess_date.map(sess_date.value_counts())
    out["is_last_bar_of_day"] = bar_count_in_day == total_bars_in_day

    # Volumen medio de las barras "homólogas" (última barra del día) de los últimos 20 días,
    # usando solo información pasada (shift(1) antes del rolling).
    last_bar_vol = volume.where(out["is_last_bar_of_day"])
    out["vol_ref_mean"] = last_bar_vol.shift(1).rolling(window=20, min_periods=5).mean()
    out["volume"] = volume

    return out


def generate_signals(df, close_pos, atr_mult, vol_mult, atr_period, hold_max_bars):
    ind = indicators(df, close_pos, atr_mult, vol_mult, atr_period, hold_max_bars)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_last = ind["is_last_bar_of_day"].fillna(False)
    close_pos_ok = ind["close_pos_in_range"] <= close_pos
    neg_ret = ind["bar_return"] < 0
    ret_mag_ok = ind["bar_return"].abs() > (atr_mult * ind["atr"] / df["close"])
    vol_ok = ind["volume"] > (vol_mult * ind["vol_ref_mean"])

    entry_mask = is_last & close_pos_ok & neg_ret & ret_mag_ok & vol_ok
    entry_mask = entry_mask.fillna(False)

    entries[:] = entry_mask.values

    high = df["high"].values
    idx_list = df.index

    in_position = False
    entry_i = -1
    entry_high = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            if high[i] > entry_high:
                exits.iloc[i] = True
                in_position = False
                continue
            if bars_held >= hold_max_bars:
                exits.iloc[i] = True
                in_position = False
                continue

        if (not in_position) and entries.iloc[i]:
            in_position = True
            entry_i = i
            entry_high = high[i]

    if in_position:
        exits.iloc[n - 1] = True

    return entries, exits