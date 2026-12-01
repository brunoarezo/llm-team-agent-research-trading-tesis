import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour_offset": (0, 4, "int"),
    "ret_thr": (0.0005, 0.02, "float"),
    "take": (0.5, 4.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_max": (2, 16, "int"),
}


def _week_ref_return(df):
    # Retorno acumulado desde el primer 'open' de la semana (lunes) hasta el
    # 'close' de la barra actual. 'first' toma el valor cronologicamente mas
    # temprano del grupo (semana), que para cualquier barra posterior ya
    # ocurrio en el pasado -> no hay fuga de futuro.
    dow = df.index.dayofweek
    week_start = df.index.normalize() - pd.to_timedelta(dow, unit="D")
    first_open = df.groupby(week_start)["open"].transform("first")
    cum_ret = (df["close"] - first_open) / first_open

    # Aislamos el retorno acumulado tal como quedo al cierre del miercoles y
    # lo propagamos hacia adelante (ffill solo mira hacia atras en el tiempo).
    wed_ret = cum_ret.where(dow == 2)
    ref_ret = wed_ret.ffill()
    return cum_ret, ref_ret, dow


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, entry_hour_offset, ret_thr, take, atr_n, hold_max):
    cum_ret, ref_ret, dow = _week_ref_return(df)
    atr = _atr(df, atr_n)
    bar_in_day = df.groupby(df.index.normalize()).cumcount()

    out = pd.DataFrame(index=df.index)
    out["week_cum_ret"] = cum_ret
    out["ref_wed_ret"] = ref_ret
    out["atr"] = atr
    out["bar_in_day"] = bar_in_day
    out["dow"] = dow
    return out


def generate_signals(df, entry_hour_offset, ret_thr, take, atr_n, hold_max):
    ind = indicators(df, entry_hour_offset, ret_thr, take, atr_n, hold_max)
    dow = ind["dow"].to_numpy()
    bar_in_day = ind["bar_in_day"].to_numpy()
    ref_ret = ind["ref_wed_ret"].to_numpy()
    atr = ind["atr"].to_numpy()
    close = df["close"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1

            tp_hit = (
                not np.isnan(entry_atr)
                and entry_atr > 0
                and (close[i] - entry_price) >= take * entry_atr
            )
            time_hit = bars_held >= hold_max
            # Ya no estamos ni en jueves ni en viernes: se acabo la ventana
            # de descarga de inventario refugio (backstop de calendario,
            # solo usa el dia de la barra actual, sin mirar al futuro).
            calendar_hit = dow[i] != 3 and dow[i] != 4

            if tp_hit or time_hit or calendar_hit:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0
            continue

        is_thu = dow[i] == 3
        is_entry_bar = is_thu and bar_in_day[i] == entry_hour_offset
        ref_i = ref_ret[i]
        cond_ret = (not np.isnan(ref_i)) and ref_i < -ret_thr

        if is_entry_bar and cond_ret:
            entries[i] = True
            in_position = True
            entry_price = close[i]
            entry_atr = atr[i] if not np.isnan(atr[i]) else np.nan
            bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s