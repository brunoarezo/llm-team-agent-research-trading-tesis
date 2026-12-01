import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_atr": (0.3, 2.5, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (1, 8, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _weekly_atr_proxy(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr_4h = tr.rolling(atr_n, min_periods=atr_n).mean()
    # aproximación de ATR semanal a partir del ATR de barras de 4h
    # (6 barras de 4h por día, 5 días hábiles => 30 barras/semana)
    weekly_atr = atr_4h * math.sqrt(30.0)
    return weekly_atr


def indicators(df, k_atr, atr_n, hold_bars, stop_atr):
    idx = df.index
    dow = idx.dayofweek  # lunes=0 ... viernes=4
    iso_year = idx.isocalendar().year.values
    iso_week = idx.isocalendar().week.values
    week_id = iso_year.astype(np.int64) * 100 + iso_week.astype(np.int64)
    week_id = pd.Series(week_id, index=idx)

    # cierre del lunes de la semana en curso: última barra cerrada del lunes
    # (o, si la semana no tuvo lunes con datos, el primer close disponible de esa semana)
    is_monday = pd.Series(dow == 0, index=idx)
    monday_close = df["close"].where(is_monday)
    # relleno hacia adelante DENTRO de cada semana usando solo información pasada
    monday_close_ffill = monday_close.groupby(week_id).ffill()
    first_close_of_week = df["close"].groupby(week_id).transform("first")
    ref_close = monday_close_ffill.fillna(first_close_of_week)

    # retorno acumulado desde el cierre de referencia del lunes hasta el close de la barra actual
    ret_sem = df["close"] / ref_close - 1.0

    weekly_atr_proxy = _weekly_atr_proxy(df, atr_n)
    weekly_atr_pct = weekly_atr_proxy / df["close"].shift(1)

    threshold = -k_atr * weekly_atr_pct

    out = pd.DataFrame(index=idx)
    out["dow"] = dow
    out["week_id"] = week_id.values
    out["ref_close_monday"] = ref_close
    out["ret_sem"] = ret_sem
    out["weekly_atr_pct"] = weekly_atr_pct
    out["threshold"] = threshold
    out["is_thu_or_fri"] = ((dow == 3) | (dow == 4)).astype(float)
    out["drawdown_trigger"] = (ret_sem < threshold).astype(float)
    return out


def generate_signals(df, k_atr, atr_n, hold_bars, stop_atr):
    ind = indicators(df, k_atr, atr_n, hold_bars, stop_atr)
    idx = df.index
    n = len(idx)

    dow = ind["dow"].values
    week_id = ind["week_id"].values
    ret_sem_closed = ind["ret_sem"].values  # calculado con el close de la barra ya cerrada
    threshold = ind["threshold"].values

    is_thu_fri = (dow == 3) | (dow == 4)
    valid = ~np.isnan(threshold) & ~np.isnan(ret_sem_closed)
    setup_on_closed_bar = valid & is_thu_fri & (ret_sem_closed < threshold)

    # la entrada se dispara en la apertura de la barra SIGUIENTE al cierre que
    # confirmó el setup -> desplazamos 1 barra hacia adelante (información pasada, permitido)
    entries = pd.Series(False, index=idx)
    entries.iloc[1:] = setup_on_closed_bar[:-1]

    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    prev_close = np.concatenate(([np.nan], close[:-1]))
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))
    tr_s = pd.Series(tr, index=idx)
    atr_local = tr_s.rolling(int(atr_n), min_periods=int(atr_n)).mean().values

    is_friday_last_bar = np.zeros(n, dtype=bool)
    for i in range(n):
        if dow[i] == 4:
            is_last_of_day = (i == n - 1) or (idx[i].date() != idx[i + 1].date())
            if is_last_of_day:
                is_friday_last_bar[i] = True

    exits = np.zeros(n, dtype=bool)
    in_pos = False
    entry_price = np.nan
    entry_bar = -1
    hold_bars_int = int(hold_bars)

    for i in range(n):
        if in_pos:
            bars_held = i - entry_bar
            stop_hit = False
            if not np.isnan(atr_local[entry_bar]) and atr_local[entry_bar] > 0:
                ret_from_entry = close[i] / entry_price - 1.0
                if ret_from_entry < -stop_atr * (atr_local[entry_bar] / entry_price):
                    stop_hit = True
            time_hit = bars_held >= hold_bars_int
            friday_close_hit = is_friday_last_bar[i]
            if stop_hit or time_hit or friday_close_hit:
                exits[i] = True
                in_pos = False
        if entries.iloc[i] and not in_pos:
            in_pos = True
            entry_price = df["open"].values[i]
            entry_bar = i

    exits_s = pd.Series(exits, index=idx)
    return entries, exits_s