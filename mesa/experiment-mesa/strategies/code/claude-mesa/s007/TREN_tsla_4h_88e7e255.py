import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# PARAM_SPACE
# ---------------------------------------------------------------------------
PARAM_SPACE = {
    "k": (0.3, 2.0, "float"),
    "stop_pct": (0.008, 0.04, "float"),
    "n_med": (20, 200, "int"),
}


def _session_parts(df):
    """Devuelve claves de sesion (dia) y mascaras de las barras 16:00/20:00."""
    day = pd.Series(df.index.date, index=df.index)
    hour = df.index.hour
    mask16 = hour == 16
    mask20 = hour == 20
    return day, mask16, mask20


def _daily_components(df, n_med):
    """Calcula, a nivel de sesion, todo lo necesario de forma causal.

    - prev_close: close de la ultima barra de la sesion ANTERIOR.
    - day_r: retorno del dia (close de 16:00 vs prev_close).
    - bar_r: retorno de la propia barra de 16:00.
    - med: mediana de |retorno de sesion a sesion| de las n_med sesiones
      PREVIAS (shift(1) antes del rolling, nunca incluye la sesion actual).
    - intraday_dd16: caida intrabarra de la barra de 16:00 (open->low),
      usada como filtro de volatilidad ligado a stop_pct.
    Todo queda indexado por "dia" (un escalar por sesion).
    """
    day, mask16, mask20 = _session_parts(df)

    close = df["close"]
    open_ = df["open"]
    low = df["low"]

    # Cierre de la ultima barra disponible de cada sesion (sirve de prev_close
    # para la sesion siguiente). Es informacion ya sellada al terminar el dia.
    session_last_close = close.groupby(day).last()
    prev_close_by_day = session_last_close.shift(1)

    # Retorno completo de sesion a sesion (prev_close -> ultimo close del dia).
    # Solo se usa desplazado un paso mas (shift(1)) para que, al evaluar la
    # sesion actual, "med" solo vea sesiones estrictamente anteriores.
    r_daily = session_last_close.pct_change()
    med_by_day = r_daily.abs().shift(1).rolling(n_med, min_periods=n_med).median()

    bar16_close = close[mask16].groupby(day[mask16]).first()
    bar16_open = open_[mask16].groupby(day[mask16]).first()
    bar16_low = low[mask16].groupby(day[mask16]).first()

    prev_close_at16 = prev_close_by_day.reindex(bar16_close.index)

    day_r = bar16_close / prev_close_at16 - 1.0
    bar_r = bar16_close / bar16_open - 1.0
    intraday_dd16 = (bar16_open - bar16_low) / bar16_open
    med_at16 = med_by_day.reindex(bar16_close.index)

    return pd.DataFrame(
        {
            "day_r": day_r,
            "med": med_at16,
            "bar_r": bar_r,
            "intraday_dd16": intraday_dd16,
        }
    )


def indicators(df, k, stop_pct, n_med):
    """Valores continuos intermedios, alineados con df.

    Los valores de cada sesion (day_r, med, bar_r, intraday_dd16) se conocen
    por completo en la barra de 16:00 de esa misma sesion; se publican en esa
    barra y tambien en la barra de 20:00 de la misma sesion (siguen siendo
    validos y ya conocidos a esa hora). En cualquier otra barra (p.ej. la de
    12:00) se deja NaN porque esa informacion todavia no existe.
    """
    day, mask16, mask20 = _session_parts(df)
    daily = _daily_components(df, n_med)

    out = pd.DataFrame(
        index=df.index, columns=["day_r", "med", "bar_r", "intraday_dd16"], dtype=float
    )

    relevant = mask16 | mask20
    day_rel = day.loc[relevant]
    for col in out.columns:
        out.loc[relevant, col] = day_rel.map(daily[col]).to_numpy()

    return out


def generate_signals(df, k, stop_pct, n_med):
    day, mask16, mask20 = _session_parts(df)
    ind = indicators(df, k, stop_pct, n_med)

    # Condicion evaluada SOLO sobre la barra sellada a las 16:00 de cada sesion.
    cond16 = (
        mask16
        & ind["med"].notna()
        & (ind["day_r"] > 0)
        & (ind["day_r"] >= k * ind["med"])
        & (ind["bar_r"] >= 0)
        # Filtro de riesgo ligado a stop_pct: si la propia barra de 16:00 ya
        # exhibe una caida intrabarra (open->low) igual o mayor que el stop,
        # se descarta la entrada porque la volatilidad del dia sugiere que el
        # stop se activaria de inmediato en la barra de 20:00.
        & (ind["intraday_dd16"] < stop_pct)
    )

    signal_days = set(day.loc[cond16].unique())

    # La entrada se ejecuta al open de la barra de 20:00 de la MISMA sesion;
    # la salida (cierre de la sesion regular) es esa misma barra: tenencia
    # maxima de una barra, sin exposicion nocturna y sin huecos cruzados.
    entry_exit_mask = mask20 & day.isin(signal_days)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)
    entries.loc[entry_exit_mask] = True
    exits.loc[entry_exit_mask] = True

    return entries, exits