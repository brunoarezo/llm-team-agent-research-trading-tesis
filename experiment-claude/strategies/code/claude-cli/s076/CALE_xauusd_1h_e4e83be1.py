import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (14, 23, "int"),      # hora (servidor) a partir de la cual se considera "cierre semanal"
    "ret_max": (0.0, 0.03, "float"),    # retorno acumulado máximo del viernes para permitir la entrada
    "exit_bars": (1, 10, "int"),        # nº de barra (1 = primera) tras la reapertura en la que se sale
}


def _compute_base(df):
    """Calcula los valores continuos intermedios usando solo información
    disponible hasta la barra actual (nada de shift(-1), rolling(center=True),
    bfill, ni estadísticos sobre la serie completa)."""
    idx = df.index
    dayofweek = idx.dayofweek          # 0=lunes ... 4=viernes, 5=sábado, 6=domingo
    hour = idx.hour

    # Retorno acumulado del viernes hasta la barra actual (cerrada).
    # transform('first') toma el primer valor de CADA día calendario, que
    # cronológicamente ya ocurrió antes o en la barra actual -> no mira futuro.
    date_s = pd.Series(idx.date, index=idx)
    open_of_day = df.groupby(date_s)["open"].transform("first")
    ret_acum_day = df["close"] / open_of_day - 1.0
    ret_acum_friday = ret_acum_day.where(dayofweek == 4)

    # Detección de la reapertura semanal: salto temporal grande respecto a la
    # barra INMEDIATAMENTE ANTERIOR (diff() compara con el pasado, nunca con
    # el futuro). Un hueco > 20h delata el cierre de fin de semana.
    time_diff_hours = idx.to_series().diff().dt.total_seconds() / 3600.0
    reopen = (time_diff_hours > 20.0).fillna(False)

    # Id de semana de trading: se incrementa cada vez que se detecta una
    # reapertura. cumsum() es puramente acumulativo hacia el pasado/presente.
    week_id = reopen.cumsum()

    # Barras transcurridas desde la reapertura (0 = primera barra de la
    # semana). cumcount() dentro de cada grupo cuenta secuencialmente desde
    # el inicio del grupo hasta la fila actual, sin usar filas futuras.
    bars_since_reopen = df.groupby(week_id).cumcount().astype(float)

    out = pd.DataFrame(index=idx)
    out["dayofweek"] = dayofweek
    out["hour"] = hour
    out["ret_acum_friday"] = ret_acum_friday
    out["reopen"] = reopen.astype(bool)
    out["bars_since_reopen"] = bars_since_reopen
    return out


def indicators(df, entry_hour, ret_max, exit_bars):
    base = _compute_base(df)
    base["entry_hour"] = float(entry_hour)
    base["ret_max"] = float(ret_max)
    base["exit_bars"] = float(exit_bars)
    return base


def generate_signals(df, entry_hour, ret_max, exit_bars):
    base = _compute_base(df)

    is_friday = base["dayofweek"] == 4
    hour_ok = base["hour"] >= entry_hour
    ret_ok = base["ret_acum_friday"] < ret_max  # NaN (no-viernes) -> comparación da False

    entries = (is_friday & hour_ok & ret_ok).fillna(False).astype(bool)

    # Sale en la barra "exit_bars" (1-indexada) desde la reapertura, es decir
    # cuando bars_since_reopen == exit_bars - 1.
    exits = (base["bars_since_reopen"] == float(exit_bars - 1)).fillna(False).astype(bool)

    return entries, exits