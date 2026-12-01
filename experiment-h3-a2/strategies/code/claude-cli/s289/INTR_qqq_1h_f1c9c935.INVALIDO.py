import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ret_min": (0.0, 0.02, "float"),      # desplazamiento minimo de la 1a barra (close/open - 1)
    "vol_mult": (0.8, 3.0, "float"),      # multiplo del volumen medio de la 1a barra
    "hold_bars": (1, 6, "int"),           # barras de 1h que se mantiene la posicion
    "vol_lookback": (5, 40, "int"),       # sesiones para promediar el volumen de la 1a barra
    "use_stop": (0, 1, "int"),            # 1 = aplicar stop intradia (close < low de la 1a barra)
}


def _session_id(df):
    # identificador de sesion (dia calendario) para agrupar barras de 1h
    return pd.Series(df.index.date, index=df.index)


def indicators(df, ret_min, vol_mult, hold_bars, vol_lookback, use_stop):
    session = _session_id(df)
    is_first_bar = session.ne(session.shift(1))
    is_first_bar.iloc[0] = True

    # valores de la primera barra de cada sesion, propagados (ffill) al resto de barras de esa sesion
    first_open = df["open"].where(is_first_bar).ffill()
    first_close = df["close"].where(is_first_bar).ffill()
    first_low = df["low"].where(is_first_bar).ffill()
    first_vol = df["volume"].where(is_first_bar).ffill()

    # cierre de la sesion anterior: el close de la barra inmediatamente previa a la 1a barra de hoy
    prev_session_close = df["close"].shift(1).where(is_first_bar).ffill()

    # media movil del volumen de la 1a barra de las ultimas N sesiones, excluyendo la sesion actual
    first_bar_vol_series = df["volume"].where(is_first_bar)
    avg_first_vol_on_first_bar = (
        first_bar_vol_series.shift(1)
        .rolling(window=vol_lookback, min_periods=max(2, vol_lookback // 2))
        .mean()
    )
    avg_first_vol = avg_first_vol_on_first_bar.where(is_first_bar).ffill()

    open_ret = first_close / first_open - 1.0
    vol_ratio = first_vol / avg_first_vol
    gap_up = first_close - prev_session_close

    # numero de barra dentro de la sesion (0 = primera barra)
    bar_in_session = session.groupby(session).cumcount()
    bar_in_session = pd.Series(bar_in_session.values, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["open_ret"] = open_ret
    out["vol_ratio"] = vol_ratio
    out["gap_up"] = gap_up
    out["first_low"] = first_low
    out["prev_session_close"] = prev_session_close
    out["bar_in_session"] = bar_in_session
    out["is_first_bar"] = is_first_bar.astype(float)
    return out


def generate_signals(df, ret_min, vol_mult, hold_bars, vol_lookback, use_stop):
    ind = indicators(df, ret_min, vol_mult, hold_bars, vol_lookback, use_stop)
    session = _session_id(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_condition = (
        (ind["open_ret"] > ret_min)
        & (ind["vol_ratio"] > vol_mult)
        & (ind["gap_up"] > 0)
        & (ind["is_first_bar"] > 0.5)
        & ind["vol_ratio"].notna()
    )

    entry_positions = np.flatnonzero(entry_condition.values)
    n = len(df)

    for entry_pos in entry_positions:
        entry_day = session.iloc[entry_pos]
        # ultima barra de la misma sesion
        same_session_mask = (session.values == entry_day)
        session_positions = np.flatnonzero(same_session_mask)
        last_session_pos = session_positions[-1]

        target_pos = min(entry_pos + hold_bars, last_session_pos)

        exit_pos = target_pos
        if use_stop >= 1:
            first_low_val = ind["first_low"].iloc[entry_pos]
            # buscar el primer cierre por debajo del low de la 1a barra, dentro de la sesion,
            # entre la barra siguiente a la entrada y el target
            for p in range(entry_pos + 1, target_pos + 1):
                if df["close"].iloc[p] < first_low_val:
                    exit_pos = p
                    break

        entries.iloc[entry_pos] = True
        exits.iloc[exit_pos] = True

    return entries, exits