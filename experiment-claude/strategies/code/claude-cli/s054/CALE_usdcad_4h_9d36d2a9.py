import numpy as np
import pandas as pd

PARAM_SPACE = {
    "dia_semana": (0, 4, "int"),
    "n_ret": (3, 15, "int"),
    "umbral": (0.3, 3.0, "float"),
    "min_ret_dias": (3, 15, "int"),
    "hold_bars": (1, 12, "int"),
}


def _daily_return_stats(df, n_ret, min_ret_dias):
    """Calcula, para cada barra, el retorno acumulado de los ultimos n_ret
    dias naturales anteriores ya cerrados (sin incluir el dia en curso),
    normalizado por la desviacion tipica de los retornos diarios."""
    close = df["close"]
    daily_close = close.resample("1D").last().dropna()
    daily_ret = daily_close.pct_change()

    # retorno acumulado de los ultimos n_ret dias cerrados (excluyendo el dia actual)
    cum_ret = daily_ret.rolling(window=n_ret, min_periods=n_ret).sum()
    # desviacion tipica de retornos diarios, con ventana expansiva minima min_ret_dias
    daily_std = daily_ret.rolling(window=max(n_ret, min_ret_dias),
                                   min_periods=min_ret_dias).std()

    z = cum_ret / daily_std.replace(0.0, np.nan)

    # Desplazamos un dia para asegurar que en la barra del "dia objetivo" solo
    # se use informacion de dias YA cerrados (el shift(1) usa el dato del dia
    # anterior, evitando look-ahead dentro del propio dia en curso).
    z_lagged = z.shift(1)

    # Reindexamos al indice intradia de 4h mediante forward-fill: cada barra
    # del dia D recibe el z calculado con datos hasta el dia D-1 (cerrado).
    z_full = z_lagged.reindex(df.index.floor("D")).values
    return pd.Series(z_full, index=df.index)


def indicators(df, dia_semana, n_ret, umbral, min_ret_dias, hold_bars):
    z = _daily_return_stats(df, n_ret, min_ret_dias)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_first_bar_of_day = pd.Series(
        df.index.floor("D") != pd.Series(df.index, index=df.index).shift(1).dt.floor("D"),
        index=df.index,
    )
    is_first_bar_of_day = is_first_bar_of_day.fillna(True)

    out = pd.DataFrame(index=df.index)
    out["z_return"] = z
    out["dow"] = dow
    out["is_target_dow"] = (dow == dia_semana)
    out["is_first_bar_of_day"] = is_first_bar_of_day
    return out


def generate_signals(df, dia_semana, n_ret, umbral, min_ret_dias, hold_bars):
    ind = indicators(df, dia_semana, n_ret, umbral, min_ret_dias, hold_bars)

    z = ind["z_return"]
    condicion_extendida = z < -umbral
    es_dia_objetivo = ind["is_target_dow"]
    primera_barra_dia = ind["is_first_bar_of_day"]

    entries = (primera_barra_dia & es_dia_objetivo & condicion_extendida).fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.values)
    exits = np.zeros(n, dtype=bool)
    for i in entry_idx:
        j = i + hold_bars
        if j < n:
            exits[j] = True
        else:
            exits[n - 1] = True

    exits = pd.Series(exits, index=df.index)
    entries = pd.Series(entries.values, index=df.index)

    return entries, exits