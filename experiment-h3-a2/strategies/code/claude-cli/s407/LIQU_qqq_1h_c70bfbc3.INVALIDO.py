import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_umbral": (0.2, 1.5, "float"),
    "session_lookback": (10, 80, "int"),
    "pos_umbral": (0.1, 0.5, "float"),
    "hold_bars": (1, 4, "int"),
}


def _session_features(df):
    """Para cada fecha de calendario, calcula con barras ya cerradas:
    - ret_sesion: retorno acumulado desde la primera barra hasta la penúltima
      barra ya cerrada del día (excluyendo la última barra del día).
    - pos_cierre: posición del cierre de la última barra dentro del rango
      alto-bajo construido SOLO con las barras ya cerradas de ese día
      (incluyendo la última barra, ya que su cierre es conocido en ese
      instante).
    - is_last: marca de si la barra es la última del día.
    Todo queda alineado con el índice de df, sin usar información futura.
    """
    dates = df.index.normalize()
    is_last = pd.Series(False, index=df.index)
    # última barra observada de cada fecha (dentro de los datos disponibles)
    last_idx_per_date = df.groupby(dates).apply(lambda g: g.index[-1])
    is_last.loc[last_idx_per_date.values] = True

    ret_sesion = pd.Series(np.nan, index=df.index)
    pos_cierre = pd.Series(np.nan, index=df.index)

    grouped = df.groupby(dates)
    for _, g in grouped:
        n = len(g)
        last_pos = n - 1
        last_label = g.index[-1]
        if n >= 2:
            # retorno de la sesion usando desde la primera barra hasta la
            # penultima barra ya cerrada (excluye la ultima barra)
            open0 = g["open"].iloc[0]
            close_prev_last = g["close"].iloc[last_pos - 1]
            if open0 != 0 and not np.isnan(open0):
                ret_sesion.loc[last_label] = (close_prev_last - open0) / open0
        # rango alto-bajo con barras ya cerradas del dia (hasta la ultima,
        # cuyo cierre es el dato que se esta evaluando en ese instante)
        high_day = g["high"].iloc[: last_pos + 1].max()
        low_day = g["low"].iloc[: last_pos + 1].min()
        close_last = g["close"].iloc[last_pos]
        rng = high_day - low_day
        if rng > 0:
            pos_cierre.loc[last_label] = (close_last - low_day) / rng

    return is_last, ret_sesion, pos_cierre


def indicators(df, ret_umbral, session_lookback, pos_umbral, hold_bars):
    is_last, ret_sesion, pos_cierre = _session_features(df)

    # Serie de retornos de sesion solo en las barras "ultima del dia"
    ret_sesion_series = ret_sesion.where(is_last)
    # desviacion tipica historica de esos retornos de sesion, usando solo
    # datos ya conocidos (shift(1) para no incluir la sesion actual)
    ret_sesion_ffill = ret_sesion_series.ffill()
    rolling_std = ret_sesion_ffill.rolling(
        window=session_lookback, min_periods=max(5, session_lookback // 2)
    ).std()
    rolling_std_prev = rolling_std.shift(1)

    umbral_valor = -ret_umbral * rolling_std_prev

    out = pd.DataFrame(index=df.index)
    out["is_last_bar"] = is_last.astype(float)
    out["ret_sesion"] = ret_sesion
    out["pos_cierre"] = pos_cierre
    out["rolling_std_prev"] = rolling_std_prev
    out["umbral_valor"] = umbral_valor
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, ret_umbral, session_lookback, pos_umbral, hold_bars):
    ind = indicators(df, ret_umbral, session_lookback, pos_umbral, hold_bars)

    is_last_bar = ind["is_last_bar"] > 0.5
    ret_sesion = ind["ret_sesion"]
    pos_cierre = ind["pos_cierre"]
    umbral_valor = ind["umbral_valor"]

    condicion_ret = ret_sesion < umbral_valor
    condicion_pos = pos_cierre < pos_umbral

    entries = is_last_bar & condicion_ret & condicion_pos
    entries = entries.fillna(False)

    # Salida: hold_bars barras despues de la entrada (conteo de barras, no de
    # sesiones), capturando el hueco de apertura de la siguiente sesion.
    n = len(df)
    entry_positions = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)

    exit_positions = entry_positions + int(hold_bars)
    exit_positions = exit_positions[exit_positions < n]
    if len(exit_positions) > 0:
        exits.iloc[exit_positions] = True

    return entries, exits