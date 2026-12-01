import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 12, "int"),
    "umbral_ret": (-0.01, 0.01, "float"),
    "hold_bars": (4, 24, "int"),
}


def indicators(df, hora_entrada, umbral_ret, hold_bars):
    """
    Indicadores continuos, sin usar información posterior a la barra actual.

    Clave anti-lookahead: el retorno de la sesión del viernes (open->close)
    solo se calcula a nivel diario y luego se DESPLAZA un día de trading
    hacia adelante (shift(1) sobre la serie diaria, es decir, un lag causal,
    no un shift(-n)). De esta forma, en cada barra del lunes el valor
    'prev_day_ret' que se observa es el retorno de una sesión ya cerrada
    (la del viernes anterior), nunca el retorno de la sesión en curso.
    No se expone ningún 'day_ret' de la sesión actual (eso sí usaría datos
    futuros dentro del propio día).
    """
    day_key = df.index.normalize()

    # Agregados por día de trading (solo se usan, más abajo, desplazados
    # un día hacia el futuro -> nunca se leen datos del día en curso).
    daily = df.groupby(day_key).agg(day_open=("open", "first"),
                                     day_close=("close", "last"))
    daily = daily.sort_index()
    daily["day_ret"] = daily["day_close"] / daily["day_open"] - 1.0

    # Retorno y día-de-semana de la sesión de trading INMEDIATAMENTE
    # anterior (lag causal de 1 día de trading dentro del propio dataset).
    prev_day_ret = daily["day_ret"].shift(1)
    prev_day_dow = pd.Series(daily.index, index=daily.index).shift(1).dt.dayofweek

    out = pd.DataFrame(index=df.index)
    out["prev_day_ret"] = day_key.map(prev_day_ret)
    out["prev_day_dow"] = day_key.map(prev_day_dow)
    out["hour"] = df.index.hour.values
    out["dow"] = df.index.dayofweek.values
    out["hora_entrada_param"] = hora_entrada
    out["umbral_ret_param"] = umbral_ret
    out["hold_bars_param"] = hold_bars
    return out


def generate_signals(df, hora_entrada, umbral_ret, hold_bars):
    ind = indicators(df, hora_entrada, umbral_ret, hold_bars)

    dow = ind["dow"]
    hour = ind["hour"]
    prev_day_ret = ind["prev_day_ret"]
    prev_day_dow = ind["prev_day_dow"]

    is_monday = dow == 0
    friday_before = prev_day_dow == 4
    carry_negativo = prev_day_ret < umbral_ret

    candidate = (is_monday & friday_before & carry_negativo &
                 (hour >= hora_entrada)).fillna(False)

    # quedarnos solo con la primera barra que cumple la condición cada día
    day_key = df.index.normalize()
    day_cum = candidate.groupby(day_key).cumsum()
    entries = candidate & (day_cum == 1)

    idx = df.index
    n = len(idx)
    exits = pd.Series(False, index=idx)

    entry_positions = np.flatnonzero(entries.to_numpy())
    for pos in entry_positions:
        entry_time = idx[pos]
        # salida por tiempo: cierre del martes a la misma hora de entrada,
        # o hold_bars barras después, lo que ocurra primero. Es una regla
        # de calendario fijada de antemano (no depende de precios futuros).
        target_time = entry_time + pd.Timedelta(days=1)  # martes, misma hora
        tue_pos = idx.searchsorted(target_time, side="left")
        hold_pos = pos + hold_bars
        exit_pos = min(hold_pos, tue_pos)
        if exit_pos >= n:
            exit_pos = n - 1
        if exit_pos <= pos:
            exit_pos = min(pos + 1, n - 1)
        exits.iloc[exit_pos] = True

    entries = entries.reindex(df.index, fill_value=False)
    exits = exits.reindex(df.index, fill_value=False)
    return entries, exits