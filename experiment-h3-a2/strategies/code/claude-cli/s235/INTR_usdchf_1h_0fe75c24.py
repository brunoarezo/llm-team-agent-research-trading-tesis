import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (6, 14, "int"),
    "umbral_ret": (-0.005, 0.01, "float"),
    "hold_bars": (3, 15, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _daily_prev_session_return(df):
    """
    Retorno de la sesion previa COMPLETA, calculado solo con barras cerradas
    y sin usar informacion del dia en curso.

    Para cada barra, se busca el close de la ultima barra del dia anterior
    completo y el close de la ultima barra de dos dias antes, usando
    unicamente datos ya conocidos en el momento de la barra (ffill hacia
    adelante, nunca hacia atras).
    """
    day = df.index.normalize()
    # dia_ordinal creciente por fecha calendario (no por barra)
    day_codes = pd.Series(day, index=df.index)

    # close de cada barra, con su dia
    close = df["close"]

    # ultimo close observado por dia (solo conocido una vez terminado ese dia)
    last_close_by_day = close.groupby(day_codes).last()

    # Para no usar informacion futura, el "ultimo close del dia D" solo puede
    # usarse en barras de dias posteriores a D. Se construye una serie
    # indexada por dia con el ultimo close, y se hace shift(1) sobre los
    # DIAS (no sobre las barras), para que el dia D solo vea el cierre del
    # dia D-1 como "dia anterior finalizado", y el de D-2 como "dos dias antes".
    unique_days = last_close_by_day.index
    last_close_prev_day = last_close_by_day.shift(1)   # cierre del dia anterior
    last_close_prev_day2 = last_close_by_day.shift(2)   # cierre de dos dias antes

    ret_by_day = (last_close_prev_day / last_close_prev_day2) - 1.0

    # Mapear de vuelta a cada barra segun su dia calendario.
    # Importante: dentro del propio dia D, el retorno de "la sesion previa
    # completa" ya es un valor fijo conocido desde la apertura del dia D
    # (depende solo de cierres de D-1 y D-2), por lo que no hay fuga de
    # informacion futura intradía.
    ret_series = day_codes.map(ret_by_day)
    ret_series.index = df.index
    return ret_series


def indicators(df, hora_entrada, umbral_ret, hold_bars, stop_atr):
    out = pd.DataFrame(index=df.index)

    out["hora"] = df.index.hour
    out["dow"] = df.index.dayofweek  # lunes=0 ... domingo=6

    out["prev_session_ret"] = _daily_prev_session_return(df)

    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    out["atr"] = tr.rolling(window=14, min_periods=14).mean()

    out["umbral_ret"] = umbral_ret
    out["hora_entrada"] = hora_entrada
    out["stop_atr"] = stop_atr
    out["hold_bars"] = hold_bars

    return out


def generate_signals(df, hora_entrada, umbral_ret, hold_bars, stop_atr):
    ind = indicators(df, hora_entrada, umbral_ret, hold_bars, stop_atr)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_mid_week = ind["dow"].isin([1, 2, 3])  # martes, miercoles, jueves
    is_hour = ind["hora"] == hora_entrada
    ret_ok = ind["prev_session_ret"] < umbral_ret

    raw_entry = is_mid_week & is_hour & ret_ok & ind["prev_session_ret"].notna()

    close = df["close"].values
    low = df["low"].values
    atr = ind["atr"].values

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    bars_in_trade = 0

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)
    raw_entry_arr = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i] and not np.isnan(atr[i]):
                in_position = True
                entry_idx = i
                entry_low = low[i]
                bars_in_trade = 0
                entries_arr[i] = True
        else:
            bars_in_trade += 1
            stop_level = entry_low - stop_atr * atr[entry_idx]
            hit_stop = close[i] < stop_level
            hit_time = bars_in_trade >= hold_bars

            if hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits