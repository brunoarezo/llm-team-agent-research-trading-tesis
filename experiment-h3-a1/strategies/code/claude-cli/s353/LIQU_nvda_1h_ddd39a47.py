import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_dia": (0.5, 3.0, "float"),
    "n_sig": (10, 60, "int"),
    "hold_max": (1, 5, "int"),
}


def _session_day_structure(df):
    """Construye, de forma causal, la fecha de cada barra, el minuto del día
    y una marca de 'última barra de la sesión' basada EXCLUSIVAMENTE en el
    horario de cierre observado en el día (o días) anteriores, nunca en el
    propio día en curso."""
    idx = df.index
    dates = pd.Series(idx.normalize(), index=idx)
    minute_of_day = pd.Series(
        [t.hour * 60 + t.minute for t in idx.time], index=idx, dtype="float64"
    )

    # Hora de cierre observada cada día (agregado propio de ese día: no se
    # usa para decidir nada DENTRO de ese mismo día, solo queda disponible
    # como referencia para los días siguientes tras desplazarlo).
    daily_close_minute = minute_of_day.groupby(dates.values).max()
    # Referencia causal: la hora de cierre del día anterior (desplazada).
    prev_day_close_minute = daily_close_minute.shift(1)

    ref_close_minute = pd.Series(
        dates.map(prev_day_close_minute).values, index=idx
    )
    is_last_bar = (minute_of_day == ref_close_minute) & ref_close_minute.notna()

    return dates, minute_of_day, is_last_bar


def _intraday_and_sigma(df, dates, is_last_bar, n_sig):
    # Apertura de la primera barra del día: conocida desde el inicio del
    # propio día (no requiere ver barras futuras).
    day_open = df["open"].groupby(dates.values).transform("first")
    # Retorno intradía ACUMULADO hasta la barra actual (causal en todo
    # momento). En la última barra del día coincide con el retorno completo
    # de la sesión.
    day_ret = np.log(df["close"]) - np.log(day_open)

    # Serie con el retorno FINAL de cada día (uno por día), tomado del valor
    # de day_ret en la última barra real de ese día. Esta tabla por día solo
    # se usará luego desplazada un día, como información de días YA
    # CERRADOS, para calcular la sigma de días futuros.
    day_final_ret = day_ret.groupby(dates.values).last()

    # sigma del día D = desviación típica de los retornos de los n_sig días
    # completos ANTERIORES a D (excluye el propio día D).
    sigma_by_day = day_final_ret.shift(1).rolling(n_sig).std()

    sigma_dia = pd.Series(dates.map(sigma_by_day).values, index=df.index)

    return day_ret, sigma_dia


def indicators(df, k_dia, n_sig, hold_max):
    dates, minute_of_day, is_last_bar = _session_day_structure(df)
    day_ret, sigma_dia = _intraday_and_sigma(df, dates, is_last_bar, n_sig)

    threshold = -k_dia * sigma_dia

    out = pd.DataFrame(index=df.index)
    out["minute_of_day"] = minute_of_day
    out["is_last_bar"] = is_last_bar.astype(float)
    out["day_ret"] = day_ret
    out["sigma_dia"] = sigma_dia
    out["threshold"] = threshold
    return out


def generate_signals(df, k_dia, n_sig, hold_max):
    dates, minute_of_day, is_last_bar = _session_day_structure(df)
    day_ret, sigma_dia = _intraday_and_sigma(df, dates, is_last_bar, n_sig)

    threshold = -k_dia * sigma_dia

    valid = sigma_dia.notna() & threshold.notna()
    entries = is_last_bar & valid & (day_ret < threshold)
    entries = entries.fillna(False)

    # Salida por tiempo: exactamente hold_max barras después de la entrada.
    # exits[t] = entries[t - hold_max] -> usa únicamente información pasada.
    exits = entries.shift(hold_max, fill_value=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits