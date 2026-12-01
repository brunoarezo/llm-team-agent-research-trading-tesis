import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (3, 16, "int"),          # semanas pasadas usadas para estimar la volatilidad diaria base
    "weak_mult": (0.3, 2.0, "float"), # multiplo de esa vol que debe superar el retorno del viernes
    "range_third": (0.15, 0.50, "float"),  # fraccion del rango semanal que define el "tercio inferior"
    "hold_bars": (2, 20, "int"),      # barras 4h maximas en la posicion
}


def _weekly_frame(df):
    """Agrega, por semana ISO, cierre del jueves, cierre del viernes, fecha del
    viernes, y max/min de la semana. Todo calculado solo con barras de esa
    misma semana (no mira fuera de ella)."""
    idx = df.index
    iso = idx.isocalendar()
    week_key = (iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)).to_numpy()
    weekday = idx.weekday

    work = pd.DataFrame(
        {
            "week_key": week_key,
            "weekday": weekday,
            "close": df["close"].to_numpy(),
            "high": df["high"].to_numpy(),
            "low": df["low"].to_numpy(),
        },
        index=idx,
    )

    rows = []
    for wk, g in work.groupby("week_key", sort=True):
        thu = g.loc[g["weekday"] == 3, "close"]
        fri = g.loc[g["weekday"] == 4, "close"]
        fri_idx = g.index[g["weekday"] == 4]
        rows.append(
            {
                "week_key": wk,
                "thu_close": thu.iloc[-1] if len(thu) else np.nan,
                "fri_close": fri.iloc[-1] if len(fri) else np.nan,
                "fri_date": fri_idx[-1].normalize() if len(fri_idx) else pd.NaT,
                "week_high": g["high"].max(),
                "week_low": g["low"].min(),
            }
        )

    weekly = pd.DataFrame(rows).set_index("week_key").sort_index()
    week_key_series = pd.Series(week_key, index=idx)
    return weekly, week_key_series


def _build_context(df, vol_n, weak_mult, range_third):
    weekly, week_key_series = _weekly_frame(df)

    # Volatilidad base: desviacion de retornos log diarios de las ultimas
    # vol_n semanas, calculada SOLO con dias ya cerrados antes del dia que
    # se evalua (shift(1) evita que el propio retorno del viernes entre en
    # su propia referencia de volatilidad).
    daily_close = df["close"].resample("D").last().dropna()
    daily_ret = np.log(daily_close / daily_close.shift(1))
    window = max(5, int(vol_n) * 5)
    daily_vol = daily_ret.rolling(window, min_periods=max(5, window // 2)).std()
    baseline_vol = daily_vol.shift(1)

    weekly["fri_vol"] = weekly["fri_date"].map(baseline_vol)
    weekly["fri_ret"] = np.log(weekly["fri_close"] / weekly["thu_close"])

    week_range = (weekly["week_high"] - weekly["week_low"]).replace(0.0, np.nan)
    weekly["pos_in_range"] = (weekly["fri_close"] - weekly["week_low"]) / week_range

    is_weak = (weekly["fri_ret"] < 0) & (weekly["fri_ret"].abs() > weak_mult * weekly["fri_vol"])
    is_lower_third = weekly["pos_in_range"] <= range_third
    weekly["setup"] = is_weak & is_lower_third

    # Se desplaza una semana: lo que se calculo con el cierre del viernes de
    # la semana N solo puede usarse para operar en la semana N+1.
    prev = weekly.shift(1)

    prev_setup = week_key_series.map(prev["setup"]).fillna(False).astype(bool)
    prev_thu_close = week_key_series.map(prev["thu_close"])
    prev_week_low = week_key_series.map(prev["week_low"])
    prev_fri_ret = week_key_series.map(prev["fri_ret"])
    prev_fri_vol = week_key_series.map(prev["fri_vol"])
    prev_pos_in_range = week_key_series.map(prev["pos_in_range"])

    is_first_of_week = week_key_series.ne(week_key_series.shift(1))

    return {
        "prev_setup": prev_setup,
        "prev_thu_close": prev_thu_close,
        "prev_week_low": prev_week_low,
        "prev_fri_ret": prev_fri_ret,
        "prev_fri_vol": prev_fri_vol,
        "prev_pos_in_range": prev_pos_in_range,
        "is_first_of_week": is_first_of_week,
    }


def indicators(df, vol_n, weak_mult, range_third, hold_bars):
    ctx = _build_context(df, vol_n, weak_mult, range_third)
    out = pd.DataFrame(index=df.index)
    out["prev_week_fri_ret"] = ctx["prev_fri_ret"]
    out["prev_week_fri_vol"] = ctx["prev_fri_vol"]
    out["prev_week_pos_in_range"] = ctx["prev_pos_in_range"]
    out["prev_week_setup"] = ctx["prev_setup"].astype(float)
    out["tp_level"] = ctx["prev_thu_close"]
    out["stop_level"] = ctx["prev_week_low"]
    out["is_first_of_week"] = ctx["is_first_of_week"].astype(float)
    # hold_bars no altera los indicadores continuos, solo la logica de salida
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, vol_n, weak_mult, range_third, hold_bars):
    ctx = _build_context(df, vol_n, weak_mult, range_third)

    entry_candidate = (ctx["is_first_of_week"] & ctx["prev_setup"]).to_numpy()
    tp_level = ctx["prev_thu_close"].to_numpy()
    stop_level = ctx["prev_week_low"].to_numpy()

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    active_tp = np.nan
    active_stop = np.nan

    for i in range(n):
        if not in_position:
            if entry_candidate[i] and not np.isnan(tp_level[i]) and not np.isnan(stop_level[i]):
                entries[i] = True
                in_position = True
                bars_in_trade = 0
                active_tp = tp_level[i]
                active_stop = stop_level[i]
        else:
            bars_in_trade += 1
            hit_time = bars_in_trade >= hold_bars
            hit_tp = close[i] > active_tp
            hit_stop = low[i] <= active_stop
            if hit_time or hit_tp or hit_stop:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
                active_tp = np.nan
                active_stop = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits