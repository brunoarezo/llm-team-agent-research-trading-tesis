import pandas as pd
import numpy as np

PARAM_SPACE = {
    "p": (0.0, 0.6, "float"),          # percentil del rango semanal (0=minimo, 1=maximo) usado como umbral de "mitad baja"
    "ret_thresh": (-0.05, 0.05, "float"),  # retorno semanal maximo admitido (negativo = exige caida semanal)
    "h": (2, 30, "int"),               # barras maximas en posicion desde la entrada
}


def _weekly_context(df):
    """Calcula, de forma causal, el estado de la semana en curso y el flag de apertura de lunes."""
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)  # Lunes=0 ... Domingo=6

    prev_dow = dow.shift(1)
    is_new_day = dow != prev_dow
    is_week_start = is_new_day & prev_dow.eq(4) & dow.isin([0, 6])

    iso = idx.isocalendar()
    week_id = pd.Series(iso["year"].astype(int).values * 100 + iso["week"].astype(int).values, index=idx)

    week_high = df.groupby(week_id)["high"].cummax()
    week_low = df.groupby(week_id)["low"].cummin()
    week_range = week_high - week_low
    week_open = df.groupby(week_id)["open"].transform("first")
    week_return = (df["close"] - week_open) / week_open

    thursday_close = df["close"].where(dow == 3).ffill()

    return dow, is_week_start, week_high, week_low, week_range, week_open, week_return, thursday_close


def indicators(df, p, ret_thresh, h):
    dow, is_week_start, week_high, week_low, week_range, week_open, week_return, thursday_close = _weekly_context(df)

    threshold_level = week_low + p * week_range

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow.astype(float)
    out["is_week_start"] = is_week_start.astype(int)
    out["week_high"] = week_high
    out["week_low"] = week_low
    out["week_range"] = week_range
    out["week_open"] = week_open
    out["week_return"] = week_return
    out["threshold_level"] = threshold_level
    out["thursday_close"] = thursday_close
    out["ret_thresh"] = ret_thresh
    out["h_param"] = float(h)
    return out


def generate_signals(df, p, ret_thresh, h):
    dow, is_week_start, week_high, week_low, week_range, week_open, week_return, thursday_close = _weekly_context(df)

    threshold_level = week_low + p * week_range

    # Valores de la ultima barra conocida (la del viernes) trasladados a la barra de entrada (lunes)
    close_prev = df["close"].shift(1)
    threshold_prev = threshold_level.shift(1)
    week_return_prev = week_return.shift(1)

    entries = (
        is_week_start
        & (close_prev <= threshold_prev)
        & (week_return_prev < ret_thresh)
    )
    entries = entries.fillna(False)

    # Salida: h barras desde la entrada, o recuperacion del cierre del jueves previo
    positions = pd.Series(np.arange(len(df)), index=df.index, dtype=float)
    entry_positions = positions.where(entries)
    last_entry_pos = entry_positions.ffill()
    bars_since_entry = positions - last_entry_pos
    exit_timeout = bars_since_entry >= h

    thursday_at_entry = thursday_close.where(entries).ffill()
    exit_recover = df["close"] >= thursday_at_entry

    exits = (exit_timeout | exit_recover) & last_entry_pos.notna()
    exits = exits.fillna(False)

    return entries.astype(bool), exits.astype(bool)