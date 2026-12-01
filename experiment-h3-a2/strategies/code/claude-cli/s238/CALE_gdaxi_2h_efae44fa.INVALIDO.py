import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (0.002, 0.02, "float"),
    "atr_n": (5, 30, "int"),
    "rango_max": (1.0, 4.0, "float"),
    "hora_entrada": (6, 20, "int"),
    "hold_bars": (1, 6, "int"),
}


def _lunes_martes_stats(df, umbral_ret, atr_n, rango_max):
    idx = df.index
    day = idx.date
    dow = idx.dayofweek
    day_group = pd.Series(day, index=idx)
    pos = pd.Series(np.arange(len(df)), index=idx)

    # ATR causal estándar (True Range con cierre previo, media móvil hacia atrás)
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Agregados por día calendario (usando solo barras de ese mismo día)
    daily_open = df["open"].groupby(day_group).transform("first")
    daily_close = df["close"].groupby(day_group).transform("last")
    daily_high = df["high"].groupby(day_group).transform("max")
    daily_low = df["low"].groupby(day_group).transform("min")
    first_pos_day = pos.groupby(day_group).transform("first")
    last_pos_day = pos.groupby(day_group).transform("last")

    # ATR de referencia: el valor ya conocido en la última barra ANTES de que
    # empezara ese día (nunca usa barras del propio día ni posteriores)
    ref_pos = (first_pos_day - 1).clip(lower=0)
    atr_ref = pd.Series(atr.values[ref_pos.values.astype(int)], index=idx)
    atr_ref[first_pos_day <= 0] = np.nan

    day_ret = daily_close / daily_open - 1.0
    day_range = daily_high - daily_low
    day_ratio = day_range / atr_ref

    # Colapsar a un valor por día calendario, en orden cronológico
    daily_dow = pd.Series(dow, index=idx).groupby(day_group).first()
    daily_ret = day_ret.groupby(day_group).first()
    daily_ratio = day_ratio.groupby(day_group).first()

    # Desplazamiento causal: el "lunes" es el día anterior en la secuencia diaria
    prev_dow = daily_dow.shift(1)
    prev_ret = daily_ret.shift(1)
    prev_ratio = daily_ratio.shift(1)

    tue_after_mon = (daily_dow == 1) & (prev_dow == 0)
    ret_lunes_daily = prev_ret.where(tue_after_mon)
    ratio_lunes_daily = prev_ratio.where(tue_after_mon)
    monday_ok_daily = (ret_lunes_daily < -umbral_ret) & (ratio_lunes_daily < rango_max)

    ret_lunes = day_group.map(ret_lunes_daily)
    ratio_lunes = day_group.map(ratio_lunes_daily)
    monday_ok = day_group.map(monday_ok_daily).fillna(False).astype(bool)

    return {
        "atr": atr,
        "ret_lunes": ret_lunes,
        "ratio_lunes": ratio_lunes,
        "monday_ok": monday_ok,
        "day_group": day_group,
        "last_pos_day": last_pos_day,
        "pos": pos,
        "dow": pd.Series(dow, index=idx),
    }


def indicators(df, umbral_ret, atr_n, rango_max, hora_entrada, hold_bars):
    st = _lunes_martes_stats(df, umbral_ret, atr_n, rango_max)
    out = pd.DataFrame(index=df.index)
    out["atr"] = st["atr"]
    out["ret_lunes"] = st["ret_lunes"]
    out["ratio_lunes"] = st["ratio_lunes"]
    out["monday_ok"] = st["monday_ok"].astype(float)
    return out


def generate_signals(df, umbral_ret, atr_n, rango_max, hora_entrada, hold_bars):
    st = _lunes_martes_stats(df, umbral_ret, atr_n, rango_max)
    dow = st["dow"]
    hour = pd.Series(df.index.hour, index=df.index)
    day_group = st["day_group"]
    last_pos_day = st["last_pos_day"]
    pos = st["pos"]
    monday_ok = st["monday_ok"]

    is_tuesday = dow == 1
    candidate = monday_ok & is_tuesday & (hour >= hora_entrada)

    # primera barra del martes que cumple la condición (posiciones anteriores
    # del mismo día ya cerradas, sin usar información futura)
    candidate_cumsum = candidate.astype(int).groupby(day_group).cumsum()
    entries = candidate & (candidate_cumsum == 1)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_positions = pos[entries].values
    last_pos_values = last_pos_day.values
    for p in entry_positions:
        p = int(p)
        target = min(p + int(hold_bars), int(last_pos_values[p]))
        target = min(target, n - 1)
        exits.iloc[target] = True

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)
    return entries, exits