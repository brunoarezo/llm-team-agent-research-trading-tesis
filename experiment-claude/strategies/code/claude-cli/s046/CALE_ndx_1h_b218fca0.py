import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_min": (0.001, 0.02, "float"),
    "hold_bars": (2, 30, "int"),
    "tp_pct": (0.003, 0.05, "float"),
}


def _prev_week_return(df):
    # Retorno de la semana ISO previa completa: cierre del último viernes
    # (o último día hábil) contra el cierre del viernes precedente.
    # Se construye únicamente con datos ya cerrados, sin mirar al futuro:
    # para cada barra se usa el último cierre semanal disponible antes de
    # esa barra, nunca el de la semana en curso.
    iso = df.index.isocalendar()
    week_id = iso.year.astype(np.int64) * 100 + iso.week.astype(np.int64)
    week_id = pd.Series(week_id.values, index=df.index)

    # Cierre de cada barra
    close = df["close"]

    # Último cierre observado de cada semana, disponible solo una vez
    # que la semana ha terminado (se detecta el cambio de week_id).
    change = week_id.ne(week_id.shift(1))
    change.iloc[0] = True

    # Cierre de la barra anterior al cambio de semana = cierre final de la
    # semana que acaba de terminar.
    week_close_at_change = close.shift(1).where(change)
    last_week_close = week_close_at_change.ffill()

    # ID de la semana a la que pertenece ese cierre "cerrado" (la semana
    # previa a la actual en cada punto).
    closed_week_id = week_id.shift(1).where(change).ffill()

    # Cuando closed_week_id cambia de valor, tenemos un nuevo cierre semanal
    # cerrado disponible; guardamos el cierre semanal cerrado anterior a ese
    # para poder calcular el retorno de "la semana previa completa".
    closed_week_change = closed_week_id.ne(closed_week_id.shift(1))
    closed_week_change.iloc[0] = True

    prev_closed_close = last_week_close.shift(1).where(closed_week_change).ffill()

    prev_week_ret = (last_week_close - prev_closed_close) / prev_closed_close

    # Marca si la barra es la primera barra hábil de una semana nueva
    # (arranque de sesión del lunes o primer día hábil).
    is_week_start = change

    return prev_week_ret, is_week_start


def indicators(df, ret_min, hold_bars, tp_pct):
    prev_week_ret, is_week_start = _prev_week_return(df)

    out = pd.DataFrame(index=df.index)
    out["prev_week_return"] = prev_week_ret
    out["is_week_start"] = is_week_start.astype(float)
    out["week_return_threshold"] = -abs(ret_min)
    return out


def generate_signals(df, ret_min, hold_bars, tp_pct):
    prev_week_ret, is_week_start = _prev_week_return(df)

    entries = is_week_start & (prev_week_ret < -abs(ret_min))
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = df["close"].values
    entry_idx = np.flatnonzero(entries.values)

    for i in entry_idx:
        entry_price = close[i]
        exit_i = min(i + int(hold_bars), n - 1)
        # Busca salida anticipada por take profit dentro de la ventana de hold.
        for j in range(i + 1, exit_i + 1):
            ret = (close[j] - entry_price) / entry_price
            if ret >= tp_pct:
                exit_i = j
                break
        exits.iloc[exit_i] = True

    return entries, exits