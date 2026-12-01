import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),      # 0=lunes ... 4=viernes
    "ma_slow": (10, 100, "int"),       # media móvil de estructura
    "ret_prev": (0.0, 0.08, "float"),  # techo de retorno de la última barra de la semana previa
    "hold_bars": (2, 40, "int"),       # barras de 4h en la posición
    "k_atr": (0.5, 5.0, "float"),      # múltiplo de ATR para el stop
}


def indicators(df, dia_entrada, ma_slow, ret_prev, hold_bars, k_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Media móvil de estructura (causal: solo usa barras hasta la actual)
    ma = close.rolling(window=ma_slow, min_periods=ma_slow).mean()

    # ATR(14) causal (True Range clásico)
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    # Retorno de barra a barra (usa shift(1), solo pasado)
    ret = close.pct_change()

    # Identificador de semana ISO (year, week) -> monótono creciente en el tiempo
    iso = df.index.isocalendar()
    week_id = iso["year"].astype(int) * 100 + iso["week"].astype(int)
    week_id = pd.Series(week_id.values, index=df.index)

    # Retorno de la ÚLTIMA barra completa de cada semana, agregado por semana.
    # shift(1) sobre la serie AGREGADA POR SEMANA desplaza al valor de la semana
    # ANTERIOR (ya cerrada por completo antes de que empiece la semana actual),
    # por lo que al mapearlo de vuelta a cada barra no se usa información futura.
    weekly_last_ret = ret.groupby(week_id).last()
    weekly_last_ret_prev = weekly_last_ret.shift(1)
    last_ret_prev_week = week_id.map(weekly_last_ret_prev)
    last_ret_prev_week = pd.Series(last_ret_prev_week.values, index=df.index)

    # Día de la semana de la propia barra (dato conocido en el instante de la barra)
    dayofweek = pd.Series(df.index.dayofweek, index=df.index)

    # Primera barra de cada día natural (comparación solo con la barra previa)
    day_id = pd.Series(df.index.normalize(), index=df.index)
    is_first_bar_of_day = day_id.ne(day_id.shift(1))

    out = pd.DataFrame(index=df.index)
    out["ma_slow"] = ma
    out["atr14"] = atr14
    out["ret"] = ret
    out["last_ret_prev_week"] = last_ret_prev_week
    out["dayofweek"] = dayofweek
    out["is_first_bar_of_day"] = is_first_bar_of_day.astype(float)
    return out


def generate_signals(df, dia_entrada, ma_slow, ret_prev, hold_bars, k_atr):
    ind = indicators(df, dia_entrada, ma_slow, ret_prev, hold_bars, k_atr)

    close = df["close"]
    low = df["low"]

    structure_ok = close > ind["ma_slow"]
    prev_week_ok = ind["last_ret_prev_week"] < ret_prev
    is_target_day = ind["dayofweek"] == dia_entrada
    is_first_bar = ind["is_first_bar_of_day"] > 0.5

    entry_candidate = (is_target_day & is_first_bar & structure_ok & prev_week_ok).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    low_vals = low.values
    atr_vals = ind["atr14"].values
    cand_vals = entry_candidate.values

    n = len(df)
    in_position = False
    entry_i = -1
    stop_level = np.nan

    for i in range(n):
        if not in_position:
            if cand_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_i = i
                a = atr_vals[i]
                if np.isnan(a):
                    a = 0.0
                stop_level = low_vals[i] - k_atr * a
        else:
            bars_held = i - entry_i
            if close_vals[i] < stop_level or bars_held >= hold_bars:
                exits.iloc[i] = True
                in_position = False

    return entries, exits