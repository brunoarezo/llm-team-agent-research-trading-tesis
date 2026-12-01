import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "umbral_ret": (-0.05, 0.05, "float"),
    "ma_n": (10, 100, "int"),
    "hold_bars": (2, 30, "int"),
    "k_stop": (1.0, 4.0, "float"),
}


def _atr(df, n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def _weekly_prev_return(df):
    # Retorno de la semana previa cerrada, evaluado en el close de cada barra.
    # Se construye con el close del último viernes disponible (barra 4h con
    # dia_semana == 4) frente al viernes anterior a ese, usando solo
    # información ya conocida hasta la barra actual (sin shift negativo).
    dow = df.index.dayofweek
    is_friday = dow == 4
    friday_close = df["close"].where(is_friday)
    # Último close de viernes conocido hasta la barra actual (incluida).
    last_friday_close = friday_close.ffill()
    # Para obtener "el viernes anterior a ese", tomamos el último_friday_close
    # y lo desplazamos solo cuando cambia de valor, comparando contra el
    # penúltimo valor distinto observado. Aproximación causal: usamos el
    # último viernes conocido en la barra anterior a cuando cambió.
    changed = last_friday_close != last_friday_close.shift(1)
    # Valor de last_friday_close justo antes del cambio más reciente:
    prev_friday_close = last_friday_close.shift(1).where(changed).ffill()
    prev_friday_close = prev_friday_close.shift(1).ffill()
    ret = last_friday_close / prev_friday_close - 1.0
    return ret


def indicators(df, dia_entrada, umbral_ret, ma_n, hold_bars, k_stop):
    close = df["close"]
    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    atr = _atr(df, 20)
    weekly_ret_prev = _weekly_prev_return(df)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["weekly_ret_prev"] = weekly_ret_prev
    out["dow"] = df.index.dayofweek.astype(float)
    return out


def generate_signals(df, dia_entrada, umbral_ret, ma_n, hold_bars, k_stop):
    n = len(df)
    close = df["close"]
    ind = indicators(df, dia_entrada, umbral_ret, ma_n, hold_bars, k_stop)
    ma = ind["ma"]
    atr = ind["atr"]
    weekly_ret_prev = ind["weekly_ret_prev"]
    dow = df.index.dayofweek

    # Primera barra de cada semana con dia_semana == dia_entrada:
    # marcamos true en la primera barra del día objetivo dentro de cada
    # semana ISO (cambio de semana respecto a la barra anterior).
    iso_week = df.index.isocalendar().week.to_numpy()
    iso_year = df.index.isocalendar().year.to_numpy()
    week_id = iso_year.astype(np.int64) * 100 + iso_week.astype(np.int64)
    week_changed = np.empty(n, dtype=bool)
    week_changed[0] = True
    week_changed[1:] = week_id[1:] != week_id[:-1]

    is_target_dow = (dow.to_numpy() == dia_entrada)

    # Primera barra del día objetivo dentro de la semana: la barra donde
    # dow == dia_entrada y, o bien cambió la semana en esta barra, o la
    # barra anterior no era ya del día objetivo dentro de la misma semana.
    same_dow_as_prev = np.empty(n, dtype=bool)
    same_dow_as_prev[0] = False
    same_dow_as_prev[1:] = (dow.to_numpy()[1:] == dow.to_numpy()[:-1]) & (~week_changed[1:])

    first_of_day_in_week = is_target_dow & (~same_dow_as_prev)

    cond_ret = weekly_ret_prev.to_numpy() < umbral_ret
    cond_trend = close.to_numpy() > ma.to_numpy()
    valid_atr = ~np.isnan(atr.to_numpy())
    valid_ma = ~np.isnan(ma.to_numpy())
    valid_ret = ~np.isnan(weekly_ret_prev.to_numpy())

    entry_candidate = (
        first_of_day_in_week
        & cond_ret
        & cond_trend
        & valid_atr
        & valid_ma
        & valid_ret
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            if entry_candidate[i]:
                in_position = True
                entry_idx = i
                entry_price = close_arr[i]
                entry_atr = atr_arr[i]
                entries[i] = True
        else:
            bars_held = i - entry_idx
            stop_level = entry_price - k_stop * entry_atr
            hit_stop = close_arr[i] < stop_level
            time_exit = bars_held >= hold_bars
            if hit_stop or time_exit:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s