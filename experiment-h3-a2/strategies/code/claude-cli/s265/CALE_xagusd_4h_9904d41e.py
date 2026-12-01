import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (0.10, 0.80, "float"),
    "atr_n": (4, 20, "int"),
    "vol_max": (1.0, 3.0, "float"),
    "hold_bars": (2, 20, "int"),
    "tp_atr": (0.10, 1.50, "float"),
}


def _weekly_stats(df, atr_n):
    """Construye, por semana ISO, las magnitudes ya CERRADAS de la semana
    anterior (rango semanal, retorno de la sesión del viernes, cierre del
    viernes) y las desplaza una semana hacia delante para que estén
    disponibles, sin usar información futura, en la primera barra de la
    semana siguiente."""

    iso = df.index.isocalendar()
    week_key = pd.Series(
        (iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)).values,
        index=df.index,
    )

    weekly = df.groupby(week_key).agg(
        week_high=("high", "max"),
        week_low=("low", "min"),
    )
    weekly["week_range"] = weekly["week_high"] - weekly["week_low"]

    fri_mask = df.index.dayofweek == 4  # viernes, sesión ya cerrada al agregar
    fri = df.loc[fri_mask]
    fri_key = week_key.loc[fri_mask]
    fri_agg = fri.groupby(fri_key).agg(
        friday_open=("open", "first"),
        friday_close=("close", "last"),
    )
    weekly = weekly.join(fri_agg)
    weekly["friday_move"] = weekly["friday_close"] - weekly["friday_open"]

    weekly = weekly.sort_index()

    min_p_atr = max(3, int(atr_n) // 2)
    weekly["atr_semanal"] = (
        weekly["week_range"].rolling(int(atr_n), min_periods=min_p_atr).mean().shift(1)
    )
    weekly["vol_median26"] = (
        weekly["week_range"].rolling(26, min_periods=5).median().shift(1)
    )
    weekly["last_week_range"] = weekly["week_range"].shift(1)
    weekly["friday_move_prev"] = weekly["friday_move"].shift(1)
    weekly["friday_close_prev"] = weekly["friday_close"].shift(1)

    return week_key, weekly


def indicators(df, umbral_ret, atr_n, vol_max, hold_bars, tp_atr):
    week_key, weekly = _weekly_stats(df, atr_n)

    ret_viernes = week_key.map(weekly["friday_move_prev"])
    atr_semanal = week_key.map(weekly["atr_semanal"])
    vol_median26 = week_key.map(weekly["vol_median26"])
    last_week_range = week_key.map(weekly["last_week_range"])
    friday_close_prev = week_key.map(weekly["friday_close_prev"])

    atr_safe = atr_semanal.where(atr_semanal > 0)
    entry_score = ret_viernes / atr_safe  # <= -umbral_ret dispara la entrada
    tp_level = friday_close_prev + tp_atr * atr_semanal

    is_week_start = week_key.ne(week_key.shift(1))

    out = pd.DataFrame(index=df.index)
    out["ret_viernes"] = ret_viernes
    out["atr_semanal"] = atr_semanal
    out["vol_median26"] = vol_median26
    out["last_week_range"] = last_week_range
    out["friday_close_prev"] = friday_close_prev
    out["entry_score"] = entry_score
    out["tp_level"] = tp_level
    out["is_week_start"] = is_week_start.astype(float)
    return out


def generate_signals(df, umbral_ret, atr_n, vol_max, hold_bars, tp_atr):
    ind = indicators(df, umbral_ret, atr_n, vol_max, hold_bars, tp_atr)

    is_week_start = ind["is_week_start"] > 0.5
    has_history = (
        ind["atr_semanal"].notna()
        & ind["vol_median26"].notna()
        & ind["ret_viernes"].notna()
        & ind["last_week_range"].notna()
    )

    cierre_debil = ind["ret_viernes"] <= (-umbral_ret * ind["atr_semanal"])
    vol_ok = ind["last_week_range"] <= (vol_max * ind["vol_median26"])

    entries = (is_week_start & has_history & cierre_debil & vol_ok).fillna(False)
    entries = entries.astype(bool)

    entry_id = entries.cumsum()
    bars_since_entry = entry_id.groupby(entry_id).cumcount()
    in_cycle = entry_id > 0

    time_exit = in_cycle & (bars_since_entry == int(hold_bars))

    tp_level_at_entry = pd.Series(
        np.where(entries.values, ind["tp_level"].values, np.nan), index=df.index
    ).ffill()
    tp_exit = in_cycle & (bars_since_entry >= 1) & (df["close"] > tp_level_at_entry)

    exits = (time_exit | tp_exit).fillna(False).astype(bool)

    return entries, exits