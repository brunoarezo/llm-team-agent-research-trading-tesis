import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (2, 14, "int"),
    "hora_salida": (12, 23, "int"),
    "umbral_ret": (-0.04, 0.04, "float"),
    "hold_max": (10, 40, "int"),
}


def _tuesday_return_series(df):
    """
    Devuelve, para cada barra intradía, el retorno del martes completo
    (cierre del martes vs cierre del lunes) usando SOLO información ya
    cerrada en calendario.

    daily_close.shift(1) fechado en el día D contiene el cierre del día D-1
    (ya completo antes de que empiece D). daily_close.shift(2) fechado en D
    contiene el cierre del día D-2. Al reindexar con ffill sobre el índice
    intradía, cualquier barra dentro del día D recibe el valor fechado en el
    inicio de D, es decir, información que ya estaba disponible ANTES de que
    D comenzara. No hay lookahead en ningún punto de la serie.
    """
    daily_close = df["close"].resample("D").last()
    close_prev1 = daily_close.shift(1).reindex(df.index, method="ffill")
    close_prev2 = daily_close.shift(2).reindex(df.index, method="ffill")
    tuesday_return = (close_prev1 - close_prev2) / close_prev2
    return close_prev1, close_prev2, tuesday_return


def indicators(df, hora_entrada, hora_salida, umbral_ret, hold_max):
    hour = pd.Series(df.index.hour, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)  # Monday=0 ... Sunday=6

    close_prev1, close_prev2, tuesday_return = _tuesday_return_series(df)

    out = pd.DataFrame(
        {
            "hour": hour,
            "dayofweek": dow,
            "monday_close": close_prev2,
            "tuesday_close": close_prev1,
            "tuesday_return": tuesday_return,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, hora_salida, umbral_ret, hold_max):
    hour = pd.Series(df.index.hour, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)  # Monday=0 ... Sunday=6

    _, _, tuesday_return = _tuesday_return_series(df)

    is_wednesday = dow == 2
    is_thursday = dow == 3

    entry_hour_ok = hour >= hora_entrada
    cond_ret_ok = tuesday_return <= umbral_ret  # NaN -> comparación False, no lookahead

    entry_candidate = is_wednesday & entry_hour_ok & cond_ret_ok
    # Solo la primera barra del miércoles que cumple la condición dispara la entrada
    entries = entry_candidate & (~entry_candidate.shift(1, fill_value=False))

    exit_hour_ok = hour >= hora_salida
    exit_candidate = is_thursday & exit_hour_ok
    # Solo la primera barra del jueves que cumple la condición dispara la salida por horario
    exits_time = exit_candidate & (~exit_candidate.shift(1, fill_value=False))

    # Salida forzada por hold_max barras en posición (medido desde la última entrada conocida,
    # solo usando información pasada/actual vía ffill)
    bar_idx = np.arange(len(df))
    entry_bar_idx = pd.Series(
        np.where(entries.values, bar_idx, np.nan), index=df.index
    ).ffill()
    bars_since_entry = bar_idx - entry_bar_idx.values
    has_entry_ref = entry_bar_idx.notna()
    hold_cross = pd.Series(bars_since_entry >= hold_max, index=df.index) & has_entry_ref
    exits_hold = hold_cross & (~hold_cross.shift(1, fill_value=False))

    exits = exits_time | exits_hold

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits