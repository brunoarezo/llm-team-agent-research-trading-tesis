import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 18, "int"),
    "max_ret_semana": (0.5, 4.0, "float"),
    "hold_bars": (2, 20, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "atr_period": (10, 30, "int"),
}


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    return atr


def indicators(df, hora_entrada, max_ret_semana, hold_bars, stop_atr, atr_period):
    idx = df.index
    atr = _atr(df, atr_period)

    dow = idx.dayofweek  # lunes=0 ... domingo=6
    hour = idx.hour

    # Ancla semanal: primera barra de la semana en curso (lunes, o domingo si el
    # mercado ya cotiza domingo por la noche). Se calcula solo con barras pasadas.
    is_week_start = (dow == 0) | ((dow == 6) & (dow.to_series(index=idx).shift(1).fillna(6) != 6))
    # Forward-fill del índice de la barra de inicio de semana (no usa futuro).
    week_start_pos = np.where(is_week_start, np.arange(len(idx)), np.nan)
    week_start_pos = pd.Series(week_start_pos, index=idx).ffill()

    close = df["close"]
    close_vals = close.values
    pos = np.arange(len(idx))
    valid = ~week_start_pos.isna()
    week_start_idx = np.where(valid, week_start_pos.values, 0).astype(int)
    week_start_close = pd.Series(np.where(valid, close_vals[week_start_idx], np.nan), index=idx)

    ret_semana = (close - week_start_close) / week_start_close
    ret_semana_atr = ret_semana * close / atr.replace(0, np.nan)

    es_viernes_hora = (dow == 4) & (hour == hora_entrada)
    es_lunes_primera = (dow == 0) & (hour != pd.Series(hour, index=idx).shift(1).reindex(idx))

    out = pd.DataFrame(
        {
            "atr": atr,
            "ret_semana": ret_semana,
            "ret_semana_atr": ret_semana_atr,
            "es_viernes_hora": es_viernes_hora.astype(float),
            "dow": dow.astype(float),
            "hour": hour.astype(float),
        },
        index=idx,
    )
    return out


def generate_signals(df, hora_entrada, max_ret_semana, hold_bars, stop_atr, atr_period):
    idx = df.index
    n = len(idx)
    ind = indicators(df, hora_entrada, max_ret_semana, hold_bars, stop_atr, atr_period)

    close = df["close"]
    atr = ind["atr"]
    dow = idx.dayofweek
    hour = idx.hour

    dow_series = pd.Series(dow, index=idx)
    prev_dow = dow_series.shift(1)
    es_lunes_primera = (dow_series == 0) & (prev_dow != 0) & prev_dow.notna()

    cond_hora = (dow_series == 4) & (hour == hora_entrada)
    cond_semana = ind["ret_semana_atr"] <= max_ret_semana
    entry_cond = cond_hora & cond_semana & atr.notna() & ind["ret_semana_atr"].notna()

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    close_vals = close.values
    atr_vals = atr.values
    entry_cond_vals = entry_cond.values
    es_lunes_vals = es_lunes_primera.values

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_since_monday_open = -1
    monday_open_seen = False

    for i in range(n):
        if in_position:
            # actualizar contador tras la reapertura del lunes
            if es_lunes_vals[i]:
                monday_open_seen = True
                bars_since_monday_open = 0
            elif monday_open_seen:
                bars_since_monday_open += 1

            floating_ret = (close_vals[i] - entry_price) / entry_price
            stop_hit = (
                not np.isnan(entry_atr)
                and entry_atr > 0
                and floating_ret < -stop_atr * entry_atr / entry_price
            )

            time_exit = monday_open_seen and bars_since_monday_open >= hold_bars

            if stop_hit or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_since_monday_open = -1
                monday_open_seen = False
                continue

        if (not in_position) and entry_cond_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_price = close_vals[i]
            entry_atr = atr_vals[i]
            bars_since_monday_open = -1
            monday_open_seen = False

    return entries, exits