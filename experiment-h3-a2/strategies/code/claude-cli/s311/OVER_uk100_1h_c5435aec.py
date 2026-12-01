import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (14, 17, "int"),
    "vol_mult": (1.2, 4.0, "float"),
    "n_vol": (5, 40, "int"),
}


def indicators(df, hora_cierre, vol_mult, n_vol):
    idx = df.index
    hours = pd.Series(idx.hour, index=idx)

    date_key = pd.Series(idx.normalize(), index=idx)
    session_high = df["high"].groupby(date_key).cummax()
    session_low = df["low"].groupby(date_key).cummin()
    session_range = session_high - session_low

    # Rango de la sesión ya cerrada: se materializa solo en la última barra
    # visible de cada día (hasta ese punto), tomando el valor final del día
    # anterior una vez conocido (shift(1) sobre el rango diario final).
    daily_final_range = session_range.groupby(date_key).transform("last")
    daily_final_range_by_day = daily_final_range.groupby(date_key).last()
    prev_day_range = daily_final_range_by_day.shift(1)
    avg_prev_range = prev_day_range.rolling(n_vol, min_periods=n_vol).mean()

    # Propagar el promedio de rango de sesiones previas (conocido al abrir el
    # dia) a cada barra de ese dia, sin usar informacion futura.
    range_ref = avg_prev_range.reindex(date_key.values)
    range_ref.index = idx

    is_close_hour = (hours == hora_cierre).astype(int)

    out = pd.DataFrame(index=idx)
    out["hours"] = hours
    out["session_range_running"] = session_range
    out["prev_day_final_range"] = prev_day_range.reindex(date_key.values).set_axis(idx)
    out["avg_prev_range_ref"] = range_ref
    out["is_close_hour"] = is_close_hour
    out["range_ratio"] = out["session_range_running"] / out["avg_prev_range_ref"]
    return out


def generate_signals(df, hora_cierre, vol_mult, n_vol):
    ind = indicators(df, hora_cierre, vol_mult, n_vol)
    idx = df.index

    is_close_hour = ind["hours"] == hora_cierre
    range_ratio = ind["range_ratio"]

    vol_filter_ok = (range_ratio.isna()) | (range_ratio <= vol_mult)

    entries = (is_close_hour & vol_filter_ok).fillna(False)

    # Salida: primera barra tras el cambio de dia (primera hora de la
    # siguiente sesion), determinada como la barra cuya hora es distinta
    # y menor que hora_cierre tras haber estado en posicion, es decir
    # simplemente la barra siguiente a cada entrada.
    exits = pd.Series(False, index=idx)
    entry_positions = np.where(entries.values)[0]
    next_positions = entry_positions + 1
    valid = next_positions < len(idx)
    exits.iloc[next_positions[valid]] = True

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits