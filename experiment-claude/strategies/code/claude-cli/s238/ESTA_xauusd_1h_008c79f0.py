import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_asia": (0, 12, "int"),      # hora servidor a partir de la cual se acepta la reapertura dom/lun
    "hora_corte": (12, 22, "int"),    # hora servidor de inicio del tramo terminal del viernes
    "k_term": (0.3, 2.5, "float"),    # umbral de debilidad terminal y objetivo de recompra, en unidades de ATR24
    "hold_asia": (2, 30, "int"),      # barras de mantenimiento de la pata de reapertura
    "hold_vier": (1, 10, "int"),      # barras máximas de mantenimiento de la pata de absorción del viernes
}


def _base_series(df, hora_corte):
    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    is_friday = dow.eq(4)
    new_friday_start = is_friday & ~is_friday.shift(1, fill_value=False)
    week_id = new_friday_start.cumsum()

    is_terminal = is_friday & (hour >= hora_corte)

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr24 = tr.rolling(24, min_periods=24).mean()

    # ancla = primer cierre/ATR del tramo terminal de cada viernes (causal, se fija una sola vez por semana)
    terminal_rank = is_terminal.groupby(week_id).cumsum()
    terminal_first = is_terminal & terminal_rank.eq(1)

    anchor_price = df["close"].where(terminal_first).groupby(week_id).ffill()
    anchor_atr = atr24.where(terminal_first).groupby(week_id).ffill()
    anchor_atr_safe = anchor_atr.replace(0.0, np.nan)

    term_ret = (df["close"] - anchor_price) / anchor_atr_safe
    term_ret_state = term_ret.groupby(week_id).ffill()

    friday_close_state = df["close"].where(is_friday).groupby(week_id).ffill()

    terminal_low_cummin = df["low"].where(is_terminal).groupby(week_id).cummin()
    terminal_low_state = terminal_low_cummin.groupby(week_id).ffill()

    return dict(
        dow=dow,
        hour=hour,
        is_friday=is_friday,
        is_terminal=is_terminal,
        week_id=week_id,
        atr24=atr24,
        term_ret=term_ret,
        term_ret_state=term_ret_state,
        friday_close_state=friday_close_state,
        terminal_low_state=terminal_low_state,
    )


def _volume_median20(df, hour, is_terminal):
    idx_terminal = df.index[is_terminal]
    sub_vol = df["volume"].loc[idx_terminal]
    sub_hour = hour.loc[idx_terminal]

    med = sub_vol.groupby(sub_hour).transform(
        lambda s: s.shift(1).rolling(20, min_periods=5).median()
    )
    vol_median20 = pd.Series(np.nan, index=df.index)
    vol_median20.loc[med.index] = med.values
    return vol_median20


def indicators(df, hora_asia, hora_corte, k_term, hold_asia, hold_vier):
    base = _base_series(df, hora_corte)
    vol_median20 = _volume_median20(df, base["hour"], base["is_terminal"])

    out = pd.DataFrame(index=df.index)
    out["atr24"] = base["atr24"]
    out["term_ret"] = base["term_ret"]
    out["term_ret_state"] = base["term_ret_state"]
    out["friday_close_state"] = base["friday_close_state"]
    out["terminal_low_state"] = base["terminal_low_state"]
    out["vol_median20"] = vol_median20
    out["volume"] = df["volume"]
    out["k_term_threshold"] = -float(k_term)
    return out


def generate_signals(df, hora_asia, hora_corte, k_term, hold_asia, hold_vier):
    base = _base_series(df, hora_corte)
    dow = base["dow"]
    hour = base["hour"]
    is_friday = base["is_friday"]
    is_terminal = base["is_terminal"]
    week_id = base["week_id"]
    atr24 = base["atr24"]
    term_ret = base["term_ret"]
    term_ret_state = base["term_ret_state"]
    friday_close_state = base["friday_close_state"]
    terminal_low_state = base["terminal_low_state"]

    vol_median20 = _volume_median20(df, hour, is_terminal)
    volume_ok = (df["volume"] > vol_median20).fillna(False)

    weak_now = (term_ret < -k_term).fillna(False)
    weak_week = (term_ret_state < -k_term).fillna(False)

    # PATA A: primer cierre del domingo/lunes con hora >= hora_asia, tras viernes terminal vendedor
    reopen_candidate = (dow.eq(6) | dow.eq(0)) & (hour >= hora_asia)
    reopen_rank = reopen_candidate.groupby(week_id).cumsum()
    first_reopen = reopen_candidate & reopen_rank.eq(1)
    entries_A = (first_reopen & weak_week).fillna(False)

    # PATA B: absorcion en el tramo terminal del viernes, con volumen por encima de su mediana horaria
    raw_B = is_terminal & weak_now & volume_ok
    raw_B_rank = raw_B.groupby(week_id).cumsum()
    entries_B = (raw_B & raw_B_rank.eq(1)).fillna(False)

    entries = (entries_A | entries_B).fillna(False).astype(bool)

    n = len(df)
    pos_idx = np.arange(n)

    # --- salidas pata A: horizonte horario, objetivo de precio, o invalidacion ---
    entry_pos_A = pd.Series(
        np.where(entries_A.values, pos_idx, np.nan), index=df.index
    ).ffill()
    bars_since_A = pd.Series(pos_idx - entry_pos_A.values, index=df.index)
    time_exit_A = bars_since_A.eq(hold_asia)

    atr_at_entry_A = pd.Series(
        np.where(entries_A.values, atr24.values, np.nan), index=df.index
    ).ffill()

    target_exit_A = (
        df["close"] > (friday_close_state + k_term * atr_at_entry_A)
    ).fillna(False)
    invalidation_exit_A = (df["close"] < terminal_low_state).fillna(False)

    has_open_A = bars_since_A >= 0
    exits_A = has_open_A & (time_exit_A | target_exit_A | invalidation_exit_A)

    # --- salidas pata B: horizonte horario o cierre forzado antes del fin de semana ---
    entry_pos_B = pd.Series(
        np.where(entries_B.values, pos_idx, np.nan), index=df.index
    ).ffill()
    bars_since_B = pd.Series(pos_idx - entry_pos_B.values, index=df.index)
    time_exit_B = bars_since_B.eq(hold_vier)

    forced_hour_exit = is_friday & (hour >= 23)
    safety_exit = (~is_friday) & is_friday.shift(1, fill_value=False)

    has_open_B = bars_since_B >= 0
    exits_B = has_open_B & (time_exit_B | forced_hour_exit | safety_exit)

    exits = (exits_A | exits_B).fillna(False).astype(bool)

    return entries, exits