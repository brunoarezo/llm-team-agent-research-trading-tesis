import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (20, 200, "int"),
    "umbral_hueco": (0.2, 3.0, "float"),
    "n_conf": (1, 12, "int"),
    "hold_bars": (4, 60, "int"),
}


def _compute(df, n_vol, umbral_hueco, n_conf, hold_bars):
    """Cálculos base compartidos por indicators() y generate_signals().
    Todo se construye con rolling/shift/ffill/cumcount/cummin, es decir,
    solo con información disponible en o antes de la barra actual.
    """
    close = df["close"]
    low = df["low"]

    weekday = pd.Series(df.index.weekday, index=df.index)

    # Nueva semana = el día de la semana baja respecto a la barra anterior
    # (cubre el caso de lunes festivo -> primer día hábil disponible, y
    # es indiferente a si existen barras de domingo en los datos).
    prev_weekday = weekday.shift(1).fillna(7)
    new_week = weekday < prev_weekday
    week_id = new_week.cumsum()

    bar_in_week = close.groupby(week_id).cumcount()
    cummin_low = low.groupby(week_id).cummin()

    # Retorno horario y volatilidad semanal (rolling causal, sin centrar)
    log_ret = np.log(close / close.shift(1))
    roll_std = log_ret.rolling(n_vol, min_periods=n_vol).std()

    is_friday = weekday == 4
    # Se guarda el cierre/vol de la última barra de viernes vista y se
    # arrastra hacia delante (ffill) hasta el próximo viernes: en todo
    # momento representa "el último viernes ya cerrado", nunca datos futuros.
    friday_close = close.where(is_friday).ffill()
    atr_friday = roll_std.where(is_friday).ffill()
    atr_friday_safe = atr_friday.replace(0.0, np.nan)

    # Hueco de reapertura, calculado solo en la primera barra de cada semana
    # y propagado (ffill) al resto de la semana: es un valor fijo por semana,
    # conocido desde el cierre de esa primera barra.
    hueco_raw = ((close - friday_close) / atr_friday_safe).where(new_week)
    hueco_week = hueco_raw.ffill()

    return {
        "bar_in_week": bar_in_week,
        "cummin_low": cummin_low,
        "friday_close": friday_close,
        "atr_friday": atr_friday,
        "hueco_week": hueco_week,
    }


def indicators(df, n_vol, umbral_hueco, n_conf, hold_bars):
    c = _compute(df, n_vol, umbral_hueco, n_conf, hold_bars)
    out = pd.DataFrame(index=df.index)
    out["hueco_semana"] = c["hueco_week"]
    out["atr_semana"] = c["atr_friday"]
    out["cierre_viernes"] = c["friday_close"]
    out["bar_en_semana"] = c["bar_in_week"].astype(float)
    out["min_low_semana"] = c["cummin_low"]
    return out


def generate_signals(df, n_vol, umbral_hueco, n_conf, hold_bars):
    c = _compute(df, n_vol, umbral_hueco, n_conf, hold_bars)

    close = df["close"]
    bar_in_week = c["bar_in_week"]
    hueco_week = c["hueco_week"]
    friday_close = c["friday_close"]

    # Mínimo de low acumulado hasta la barra ANTERIOR a la de entrada
    # (excluye el low de la propia barra de entrada). Al desplazar 1
    # posición seguimos dentro de la misma semana porque n_conf >= 1,
    # así que la barra de entrada nunca es la primera de la semana.
    min_low_previo = c["cummin_low"].shift(1)

    hueco_bajista_anormal = hueco_week < -umbral_hueco
    no_nuevo_minimo = close >= min_low_previo

    entries = (bar_in_week == n_conf) & hueco_bajista_anormal & no_nuevo_minimo
    entries = entries.fillna(False).astype(bool)

    barra_salida_por_tiempo = n_conf + hold_bars
    salida_tiempo = bar_in_week == barra_salida_por_tiempo
    salida_hueco_cerrado = (
        (close > friday_close)
        & (bar_in_week >= n_conf)
        & (bar_in_week <= barra_salida_por_tiempo)
    )

    exits = (salida_tiempo | salida_hueco_cerrado) & hueco_bajista_anormal
    exits = exits.fillna(False).astype(bool)

    return entries, exits