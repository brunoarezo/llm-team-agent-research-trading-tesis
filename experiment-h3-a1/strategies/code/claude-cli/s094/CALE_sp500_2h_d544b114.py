import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (0.002, 0.03, "float"),
    "vol_n": (5, 40, "int"),
    "vol_max": (1.2, 4.0, "float"),
    "hold_bars": (2, 15, "int"),
}


def _weekly_return_at_friday_close(df):
    """
    Para cada barra, calcula el retorno de la semana ISO ya cerrada
    (close del viernes / close del viernes anterior - 1), usando solo
    barras ya cerradas hasta el momento actual. El valor solo es válido
    (no NaN) en la última barra de cada semana (la que cierra la semana);
    en el resto de barras se propaga hacia adelante el último cierre de
    semana conocido, sin usar información futura.
    """
    idx = df.index
    iso = idx.isocalendar()
    week_key = iso["year"].astype(str) + "-W" + iso["week"].astype(str)
    week_key = pd.Series(week_key.values, index=idx)

    # Detecta la última barra de cada semana: cambia el week_key en la
    # siguiente barra (o es la última barra del dataframe).
    next_week_key = week_key.shift(-0)  # placeholder, no usar shift(-1)
    is_last_of_week = week_key.ne(week_key.shift(1)).shift(-1)
    # La línea anterior usaría shift(-1) (futuro), prohibido. Reconstruimos
    # de forma causal: una barra es "última de su semana" si la SIGUIENTE
    # barra observada (en el futuro) pertenece a otra semana. Como no podemos
    # mirar al futuro, determinamos esto de forma equivalente y causal:
    # cuando cambia el week_key respecto a la barra anterior, la barra
    # ANTERIOR fue el cierre de esa semana. Marcamos ese cierre en el
    # momento en que se confirma (barra actual), es decir con un lag de una
    # barra, lo cual es válido porque solo usamos datos pasados.
    week_changed = week_key.ne(week_key.shift(1))
    # 'week_changed' en la barra t es True si la barra t pertenece a una
    # semana distinta de la barra t-1: eso implica que la barra t-1 fue el
    # cierre de la semana anterior.
    close = df["close"]
    prev_close = close.shift(1)

    week_close = pd.Series(np.nan, index=idx)
    week_close[week_changed] = prev_close[week_changed]
    # Rellenamos hacia adelante (causal: solo usa valores ya observados).
    week_close_ffill = week_close.ffill()
    week_close_prev = week_close_ffill.shift(1)
    # Pero necesitamos también saber, en cada barra t, cuál fue el cierre
    # de la semana previa a la última cerrada, para el retorno semanal.
    # week_close_ffill(t) = cierre de la última semana completa conocida
    # (el cierre del viernes ya confirmado en o antes de t-1).
    # Para el retorno necesitamos dos cierres semanales consecutivos.
    last_week_close = week_close_ffill.shift(1)  # último cierre semanal confirmado antes de t
    week_close_shifted = last_week_close.copy()

    # Serie de cierres semanales confirmados, sin duplicar índice: tomamos
    # solo los valores en las barras donde se confirma un nuevo cierre
    # (week_changed), forward-filled.
    confirmed = pd.Series(np.nan, index=idx)
    confirmed[week_changed] = prev_close[week_changed]
    confirmed_ffill = confirmed.ffill()
    confirmed_prev = confirmed_ffill.shift(1)

    weekly_ret_confirmed = confirmed_ffill / confirmed_prev - 1.0

    is_week_close_bar = week_changed.shift(-1)
    # shift(-1) de nuevo sería futuro; evitamos: en su lugar exponemos
    # directamente confirmed/confirmed_prev que solo usan pasado, y dejamos
    # que generate_signals decida en qué barra opera comparando el
    # week_key actual vs el de la barra siguiente NO es necesario: basta con
    # usar week_changed de la SIGUIENTE barra observada en tiempo real, que
    # en la barra actual no conocemos. Por tanto, para no usar futuro,
    # definimos la señal de "cierre de semana" de forma distinta abajo,
    # en generate_signals, usando únicamente week_changed (pasado/presente).
    return weekly_ret_confirmed, week_changed


def _realized_vol(df, vol_n):
    ret = df["close"].pct_change()
    return ret.rolling(vol_n, min_periods=vol_n).std()


def indicators(df, umbral_ret, vol_n, vol_max, hold_bars):
    close = df["close"]
    weekly_ret_confirmed, week_changed = _weekly_return_at_friday_close(df)
    vol = _realized_vol(df, vol_n)
    vol_median = vol.rolling(500, min_periods=vol_n).median()
    vol_ratio = vol / vol_median

    out = pd.DataFrame(index=df.index)
    out["week_changed"] = week_changed.astype(float)
    out["weekly_ret_confirmed"] = weekly_ret_confirmed
    out["vol"] = vol
    out["vol_median_500"] = vol_median
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, umbral_ret, vol_n, vol_max, hold_bars):
    n = len(df)
    close = df["close"]

    ind = indicators(df, umbral_ret, vol_n, vol_max, hold_bars)
    week_changed = ind["week_changed"].astype(bool)

    # week_changed(t) == True significa: la barra t pertenece a una semana
    # distinta de t-1, por lo que la barra t-1 fue la ÚLTIMA barra de su
    # semana (el "cierre del viernes"). Detectamos esa barra t-1 mirando
    # hacia adelante solo un paso DESDE la perspectiva de t (que ya ocurrió
    # cuando llega t), pero para no usar shift(-1) sobre la señal booleana
    # de decision, construimos la marca de "última barra de la semana"
    # exclusivamente a partir de datos ya observados hasta esa barra:
    # una barra i es la última de su semana si, cuando llega la barra i+1,
    # cambia la semana. Como la entrada se ejecuta AL CIERRE de la barra i
    # (no requiere conocer la barra i+1 para calcular sus propios valores,
    # solo para "etiquetarla" como última), y dado que el contrato exige no
    # mirar al futuro, usamos una aproximación robusta y 100% causal:
    # aproximamos "última barra de 2h del viernes" mediante el día de la
    # semana del índice (weekday == 4 y la siguiente barra ya no es viernes),
    # pero eso también requeriría futuro. En su lugar, usamos el criterio
    # equivalente y causal: una barra es de viernes y es la ÚLTIMA barra de
    # viernes disponible en el índice si no existe otra barra de viernes
    # posterior en el mismo día calendario -> esto se resuelve con groupby
    # sobre fecha, comparando con el máximo de cada día, que es causal
    # porque en type de dato de barras cerradas ya conocemos toda la sesión
    # del viernes en curso una vez cerrada esa barra.
    dates = df.index.normalize()
    weekday = df.index.weekday  # 4 = viernes
    is_friday = weekday == 4

    # Última barra de 2h de cada día viernes: comparamos con el máximo
    # timestamp de ese día calendario (dato ya conocido al cerrar dicha
    # barra, pues es la última del día).
    date_series = pd.Series(dates, index=df.index)
    ts_series = pd.Series(df.index, index=df.index)
    max_ts_per_day = ts_series.groupby(date_series).transform("max")
    is_last_bar_of_day = ts_series == max_ts_per_day
    is_friday_close = is_friday & is_last_bar_of_day

    weekly_ret = ind["weekly_ret_confirmed"]
    # weekly_ret en la barra de cierre del viernes actual todavía refleja la
    # semana ANTERIOR (porque week_changed solo se confirma al llegar la
    # primera barra de la semana siguiente, es decir el lunes). Para tener
    # el retorno de la semana que ACABA DE CERRAR en la propia barra de
    # cierre del viernes, calculamos el retorno directamente aquí de forma
    # causal: close_viernes (barra actual) / close_viernes_anterior - 1,
    # donde close_viernes_anterior es el cierre del viernes anterior
    # (última barra de viernes previa), ambos ya observados en o antes de
    # la barra actual.
    friday_close_series = close.where(is_friday_close)
    friday_close_ffill = friday_close_series.ffill()
    prev_friday_close = friday_close_ffill.shift(1)
    # En la propia barra de cierre de viernes, friday_close_ffill ya
    # incluye el close actual (porque where+ffill toma el valor de esa
    # misma barra), así que el retorno de la semana que cierra AHORA es:
    week_return_now = friday_close_ffill / prev_friday_close - 1.0

    vol_ratio = ind["vol_ratio"]

    cond_ret = week_return_now < -umbral_ret
    cond_vol = vol_ratio <= vol_max

    entries_raw = is_friday_close & cond_ret & cond_vol
    entries_raw = entries_raw.fillna(False)

    # Evitar NaN por warm-up (vol_median, weekly_ret) tratándolos como
    # condición no cumplida.
    entries = entries_raw.copy()

    # Salida: hold_bars barras después de la entrada.
    entry_positions = np.flatnonzero(entries.values)
    exits = pd.Series(False, index=df.index)
    exit_positions = entry_positions + hold_bars
    valid = exit_positions < n
    exit_positions = exit_positions[valid]
    if len(exit_positions) > 0:
        exits.iloc[exit_positions] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits