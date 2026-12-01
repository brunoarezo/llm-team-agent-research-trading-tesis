import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_gap": (0.3, 2.0, "float"),          # umbral de magnitud del hueco vs volatilidad de huecos recientes
    "atr_daily_period": (10, 40, "int"),   # ventana del ATR diario usado para normalizar el hueco
    "atr_h_period": (5, 40, "int"),        # ventana del ATR horario usado para el stop
    "n_gap_sessions": (10, 40, "int"),     # nº de sesiones para medir la volatilidad típica del hueco
    "stop_atr_mult": (0.5, 2.5, "float"),  # múltiplo de ATR horario para el stop de protección
}


def _session_day(df):
    return pd.Series(df.index.date, index=df.index)


def _daily_atr_pct_lagged(df, day, atr_daily_period):
    """ATR diario (en % del cierre) conocido al INICIO de cada sesión.
    Se agrega por día (usa solo velas de ese propio día, lo cual es correcto
    para construir la barra diaria) y luego se desplaza un día completo,
    de modo que el valor asignado a la sesión D solo usa información de
    sesiones D-1, D-2, ... (sin fuga hacia adelante)."""
    daily_high = df["high"].groupby(day).max()
    daily_low = df["low"].groupby(day).min()
    daily_close = df["close"].groupby(day).last()
    daily_prev_close = daily_close.shift(1)

    daily_tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - daily_prev_close).abs(),
            (daily_low - daily_prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    daily_atr = daily_tr.rolling(atr_daily_period, min_periods=atr_daily_period).mean()
    daily_atr_pct = daily_atr / daily_close
    daily_atr_pct_lagged = daily_atr_pct.shift(1)  # disponible al abrir la sesión siguiente

    return day.map(daily_atr_pct_lagged)


def indicators(df, k_gap, atr_daily_period, atr_h_period, n_gap_sessions, stop_atr_mult):
    close, open_, high, low = df["close"], df["open"], df["high"], df["low"]

    day = _session_day(df)
    first_bar = day.ne(day.shift(1))  # primera barra de cada sesión (incluida la primera fila)

    # --- hueco de apertura normalizado por ATR diario (lag de 1 sesión) ---
    prev_close = close.shift(1)
    gap_raw = np.log(open_) - np.log(prev_close)

    atr_daily_pct = _daily_atr_pct_lagged(df, day, atr_daily_period)
    gap_norm = gap_raw / atr_daily_pct.replace(0, np.nan)

    # volatilidad típica de los huecos de las últimas n_gap_sessions sesiones,
    # excluyendo la sesión actual (shift(1) en el espacio de sesiones)
    gaps_sessions = gap_norm[first_bar]
    gap_vol_sessions = gaps_sessions.rolling(n_gap_sessions, min_periods=5).std().shift(1)
    gap_vol = pd.Series(np.nan, index=df.index)
    gap_vol.loc[gap_vol_sessions.index] = gap_vol_sessions.values

    # --- confirmación de absorción: cierre respecto a su propio punto medio ---
    midpoint_offset = close - (low + 0.5 * (high - low))

    # --- ATR horario para el stop ---
    prev_close_h = close.shift(1)
    tr_h = pd.concat(
        [high - low, (high - prev_close_h).abs(), (low - prev_close_h).abs()], axis=1
    ).max(axis=1)
    atr_h = tr_h.rolling(atr_h_period, min_periods=atr_h_period).mean()

    # --- niveles de gestión (solo tienen sentido en la barra de entrada) ---
    target_price = prev_close * np.exp(0.3 * gap_raw)   # recuperación del 70% del hueco
    stop_price = close - stop_atr_mult * atr_h

    return pd.DataFrame(
        {
            "gap_raw": gap_raw,
            "gap_norm": gap_norm,
            "atr_daily_pct": atr_daily_pct,
            "gap_vol": gap_vol,
            "midpoint_offset": midpoint_offset,
            "atr_h": atr_h,
            "target_price": target_price,
            "stop_price": stop_price,
        },
        index=df.index,
    )


def generate_signals(df, k_gap, atr_daily_period, atr_h_period, n_gap_sessions, stop_atr_mult):
    ind = indicators(df, k_gap, atr_daily_period, atr_h_period, n_gap_sessions, stop_atr_mult)

    day = _session_day(df)
    first_bar = day.ne(day.shift(1))
    session_id = first_bar.cumsum()

    condition_gap = first_bar & (ind["gap_norm"] < 0) & (ind["gap_norm"].abs() > k_gap * ind["gap_vol"])
    condition_absorption = ind["midpoint_offset"] > 0

    entries = (condition_gap & condition_absorption & ind["atr_h"].notna()).fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    target_arr = ind["target_price"].to_numpy()
    stop_arr = ind["stop_price"].to_numpy()
    sess = session_id.to_numpy()
    entry_flags = entries.to_numpy()

    exits = np.zeros(n, dtype=bool)
    in_position = False
    cur_target = np.nan
    cur_stop = np.nan
    cur_session = -1

    for i in range(n):
        if in_position:
            is_last_of_session = (i == n - 1) or (sess[i + 1] != cur_session)
            hit_target = (not np.isnan(cur_target)) and close[i] >= cur_target
            hit_stop = (not np.isnan(cur_stop)) and close[i] <= cur_stop
            if hit_target or hit_stop or is_last_of_session:
                exits[i] = True
                in_position = False

        if (not in_position) and entry_flags[i]:
            in_position = True
            cur_session = sess[i]
            cur_target = target_arr[i]
            cur_stop = stop_arr[i]

    exits_series = pd.Series(exits, index=df.index)
    entries = entries.astype(bool)

    return entries, exits_series