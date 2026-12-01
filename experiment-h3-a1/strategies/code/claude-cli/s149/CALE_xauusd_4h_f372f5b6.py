import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_max": (-0.02, 0.08, "float"),
    "hold_bars": (1, 4, "int"),
}


def indicators(df, ret_max, hold_bars):
    idx = df.index
    dow = np.asarray(idx.dayofweek, dtype=float)
    hour = np.asarray(idx.hour, dtype=float)

    is_friday = dow == 4

    # Umbral de "última hora del viernes" calculado de forma expansiva
    # (causal): en cada barra solo usa horas de viernes ya observadas hasta
    # esa barra, nunca datos futuros. Tras la primera semana converge a la
    # hora fija de cierre semanal del feed de datos, sin asumir un huso
    # horario concreto.
    friday_hour_masked = pd.Series(np.where(is_friday, hour, np.nan), index=idx)
    friday_close_hour_running = friday_hour_masked.expanding().max()

    is_friday_close = pd.Series(
        is_friday & (hour == friday_close_hour_running.to_numpy()),
        index=idx,
    )

    # Precio de cierre del viernes anterior, conocido de forma causal:
    # shift(1) mira hacia atrás y ffill solo propaga valores ya pasados
    # (nunca información futura).
    friday_close_marker = df["close"].where(is_friday_close)
    prev_friday_close = friday_close_marker.shift(1).ffill()
    weekly_return = df["close"] / prev_friday_close - 1.0

    # Barra de reapertura tras el fin de semana: primer dato cuyo día de la
    # semana ya no es viernes y el inmediatamente anterior sí lo era. Solo
    # usa la barra actual y la previa (shift(1), hacia atrás).
    prev_dow = pd.Series(dow, index=idx).shift(1)
    is_reopen = pd.Series((prev_dow == 4) & (dow != 4), index=idx)

    reopen_id = is_reopen.cumsum()
    bars_since_reopen = pd.Series(1, index=idx).groupby(reopen_id).cumcount()
    bars_since_reopen = bars_since_reopen.where(reopen_id > 0)

    out = pd.DataFrame(index=idx)
    out["weekly_return"] = weekly_return
    out["is_friday_close"] = is_friday_close.astype(float)
    out["is_reopen"] = is_reopen.astype(float)
    out["bars_since_reopen"] = bars_since_reopen.astype(float)
    out["friday_close_hour_running"] = friday_close_hour_running
    return out


def generate_signals(df, ret_max, hold_bars):
    ind = indicators(df, ret_max, hold_bars)

    entries = (
        (ind["is_friday_close"] > 0.5)
        & ind["weekly_return"].notna()
        & (ind["weekly_return"] < ret_max)
    )

    exits = ind["bars_since_reopen"] == (hold_bars - 1)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits