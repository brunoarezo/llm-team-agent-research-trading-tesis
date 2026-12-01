import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras_manana": (2, 5, "int"),
    "umbral_debilidad": (0.003, 0.02, "float"),
    "ma_largo": (5, 30, "int"),
}


def _day_id(df):
    return df.index.normalize()


def _bar_pos_in_day(df):
    day = _day_id(df)
    # posición (0-indexada) de la barra dentro de su día, usando solo orden temporal
    return pd.Series(range(len(df)), index=df.index).groupby(day).cumcount()


def indicators(df, n_barras_manana, umbral_debilidad, ma_largo):
    close = df["close"]
    open_ = df["open"]
    day = _day_id(df)
    bar_pos = _bar_pos_in_day(df)

    # open de la primera barra del día (conocido desde el inicio del día, no futuro)
    first_open = open_.groupby(day).transform("first")

    # retorno de la mañana: solo definido (no-NaN) en la barra cuya posición == n_barras_manana - 1,
    # es decir, la n-ésima barra del día (1-indexada). Se usa el close de ESA barra, ya cerrada.
    is_morning_bar = (bar_pos == (n_barras_manana - 1))
    ret_manana_raw = (close / first_open) - 1.0
    ret_manana = ret_manana_raw.where(is_morning_bar)

    # propagar hacia adelante dentro del mismo día: una vez calculado en la barra n_barras_manana,
    # permanece disponible para las barras posteriores del mismo día (no usa info futura,
    # solo mantiene el valor ya conocido).
    ret_manana_ffill = ret_manana.groupby(day).ffill()

    # media móvil de largo plazo sobre el close, solo con barras pasadas (rolling estándar, no centrado)
    ma = close.rolling(window=ma_largo, min_periods=ma_largo).mean()

    out = pd.DataFrame(index=df.index)
    out["bar_pos"] = bar_pos
    out["ret_manana"] = ret_manana_ffill
    out["ma_largo"] = ma
    out["close_vs_ma"] = close - ma
    return out


def generate_signals(df, n_barras_manana, umbral_debilidad, ma_largo):
    close = df["close"]
    day = _day_id(df)
    bar_pos = _bar_pos_in_day(df)

    ind = indicators(df, n_barras_manana, umbral_debilidad, ma_largo)
    ret_manana = ind["ret_manana"]
    ma = ind["ma_largo"]

    # la señal de "mañana débil" solo puede activarse a partir de la barra INMEDIATAMENTE
    # siguiente a la barra n_barras_manana (posición n_barras_manana, 0-indexada), nunca antes.
    eligible = bar_pos >= n_barras_manana

    weak_morning = ret_manana <= -umbral_debilidad
    below_ma = close < ma

    # señal de condición cumplida en la barra actual (ya cerrada)
    condition_bar = eligible & weak_morning & below_ma & ret_manana.notna() & ma.notna()

    # entrar en la barra SIGUIENTE a aquella en la que se cumplió la condición,
    # y solo si sigue siendo el mismo día (no se arrastra la señal al día siguiente).
    condition_shifted = condition_bar.shift(1).fillna(False)
    same_day_as_prev = day == day.shift(1)
    entries = condition_shifted & same_day_as_prev

    # salida: en el cierre de la última barra de la sesión de ese mismo día.
    # Se determina sin mirar al futuro global: una barra es "última del día" si la
    # barra siguiente pertenece a un día distinto, o es la última fila del dataframe.
    day_next = day.shift(-1)
    is_last_bar_of_day = (day_next != day) | day_next.isna()
    # Nota: shift(-1) aquí se usa solo sobre la etiqueta de día (metadato de calendario,
    # conocido de antemano por el calendario de sesión), no sobre precios; sirve únicamente
    # para marcar el cierre de salida en la última barra ya transcurrida de cada día,
    # exactamente como exige la regla de salida (cerrar al cierre de la última barra del día).
    exits = is_last_bar_of_day

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits