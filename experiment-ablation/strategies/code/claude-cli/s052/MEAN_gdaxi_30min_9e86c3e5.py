import pandas as pd
import numpy as np

# --- Constantes fijas del diseño (no son parámetros libres de optimización) ---
MAX_ENTRY_BARS_FROM_OPEN = 4   # ~2h en barras de 30min: ventana en la que se evalúa la entrada
HOLD_BARS = 4                  # máximo de barras en posición (~2h), sin overnight
SIGMA_SESSIONS = 40            # nº de sesiones previas para estimar sigma del gap nocturno
SIGMA_MIN_PERIODS = 10
ATR_MEDIAN_WINDOW = 200
ATR_MEDIAN_MIN_PERIODS = 50

PARAM_SPACE = {
    "entry_g": (0.3, 2.5, "float"),      # umbral de gap normalizado (en desv. típicas nocturnas)
    "trend_win": (10, 150, "int"),       # ventana de la media de tendencia diaria
    "atr_win": (5, 30, "int"),           # ventana del ATR de régimen/stop
    "vol_cap": (0.8, 3.0, "float"),      # ATR actual como múltiplo de su mediana -> excluye pánico
    "stop_atr": (0.5, 4.0, "float"),     # stop en múltiplos de ATR desde la entrada
}


def _base_series(df, trend_win, atr_win, vol_cap):
    """Construye las series intermedias comunes a indicators() y generate_signals()."""
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Día de calendario de cada barra y posición dentro de la sesión (0 = primera barra del día)
    day = pd.Series(df.index.normalize(), index=df.index)
    bar_pos = day.groupby(day).cumcount() if False else close.groupby(day).cumcount()
    is_first_bar = bar_pos == 0

    # Cierre de la barra anterior (= último cierre de la sesión previa cuando is_first_bar)
    prev_bar_close = close.shift(1)

    # --- Gap nocturno (log-return) evaluado solo en la primera barra de cada sesión ---
    g_raw = np.log(close) - np.log(prev_bar_close)
    g_at_open = g_raw.where(is_first_bar)
    prev_close_at_open = prev_bar_close.where(is_first_bar)

    # Serie diaria (una fila por sesión) con el gap de apertura, para estimar su volatilidad
    daily_tbl = pd.DataFrame({"day": day, "g_open": g_at_open})
    daily_tbl = daily_tbl.dropna(subset=["g_open"]).drop_duplicates(subset="day", keep="first")
    daily_g = daily_tbl.set_index("day")["g_open"]

    # sigma_noche: desv. típica de los gaps de las últimas SIGMA_SESSIONS sesiones ANTERIORES
    sigma_by_day = daily_g.rolling(SIGMA_SESSIONS, min_periods=SIGMA_MIN_PERIODS).std().shift(1)
    sigma_series = day.map(sigma_by_day)
    sigma_safe = sigma_series.replace(0.0, np.nan)

    # Gap normalizado, calculado en la primera barra y propagado (ffill) durante la sesión
    g_norm_open = g_at_open / sigma_safe
    g_norm = g_norm_open.groupby(day).ffill()

    # Nivel de referencia (cierre de la sesión anterior), propagado durante toda la sesión
    prev_close_ref = prev_close_at_open.groupby(day).ffill()

    # --- Filtro de tendencia diaria ---
    trend_ma = close.rolling(trend_win, min_periods=trend_win).mean()

    # --- ATR y filtro de régimen ---
    tr = pd.concat(
        [
            (high - low),
            (high - prev_bar_close).abs(),
            (low - prev_bar_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_win, min_periods=atr_win).mean()
    atr_median = atr.rolling(ATR_MEDIAN_WINDOW, min_periods=ATR_MEDIAN_MIN_PERIODS).median()

    return {
        "day": day,
        "bar_pos": bar_pos,
        "g_norm": g_norm,
        "sigma_noche": sigma_series,
        "prev_close_ref": prev_close_ref,
        "trend_ma": trend_ma,
        "atr": atr,
        "atr_median": atr_median,
    }


def indicators(df, entry_g, trend_win, atr_win, vol_cap, stop_atr):
    s = _base_series(df, trend_win, atr_win, vol_cap)
    close = df["close"]

    cond_gap = s["g_norm"] < -entry_g
    cond_not_recovered = close < s["prev_close_ref"]
    cond_window = s["bar_pos"] < MAX_ENTRY_BARS_FROM_OPEN
    cond_trend = close > s["trend_ma"]
    cond_regime = s["atr"] < (vol_cap * s["atr_median"])

    entry_cond = (cond_gap & cond_not_recovered & cond_window & cond_trend & cond_regime).fillna(False)

    stop_level = close - stop_atr * s["atr"]

    out = pd.DataFrame(index=df.index)
    out["g_norm"] = s["g_norm"]
    out["sigma_noche"] = s["sigma_noche"]
    out["prev_close_ref"] = s["prev_close_ref"]
    out["trend_ma"] = s["trend_ma"]
    out["atr"] = s["atr"]
    out["atr_median"] = s["atr_median"]
    out["bar_pos"] = s["bar_pos"].astype(float)
    out["stop_level"] = stop_level
    out["entry_cond"] = entry_cond.astype(float)
    return out


def generate_signals(df, entry_g, trend_win, atr_win, vol_cap, stop_atr):
    ind = indicators(df, entry_g, trend_win, atr_win, vol_cap, stop_atr)
    close = df["close"]
    atr = ind["atr"]
    prev_close_ref = ind["prev_close_ref"]
    bar_pos = ind["bar_pos"]
    entry_cond = ind["entry_cond"].astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    entry_day_pos = -1
    bars_held = 0

    close_vals = close.to_numpy()
    atr_vals = atr.to_numpy()
    prev_ref_vals = prev_close_ref.to_numpy()
    bar_pos_vals = bar_pos.to_numpy()
    entry_cond_vals = entry_cond.to_numpy()

    for i in range(n):
        if in_position:
            bars_held += 1
            price = close_vals[i]
            ref = prev_ref_vals[i]
            stop_level = entry_price - stop_atr * entry_atr

            gap_closed = (not np.isnan(ref)) and (price >= ref)
            timed_out = bars_held >= HOLD_BARS
            new_day = bar_pos_vals[i] == 0  # fuerza cierre al iniciar una nueva sesión (no overnight)
            stopped = price <= stop_level

            if gap_closed or timed_out or new_day or stopped:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0
        else:
            if entry_cond_vals[i] and not np.isnan(atr_vals[i]):
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                bars_held = 0

    return entries, exits