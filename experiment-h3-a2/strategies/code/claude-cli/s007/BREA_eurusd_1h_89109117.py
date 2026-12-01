import pandas as pd
import numpy as np

# Ventana horaria de Londres (hora de apertura real de Londres, no parametrizable:
# es parte del disparador estructural de la tesis, no un parametro de ajuste fino).
LONDON_WINDOW_START_HOUR = 7
LONDON_WINDOW_END_HOUR = 11  # exclusivo

# Ventana de la mediana de ATR usada como filtro de compresion. Se mantiene fija
# porque su rol es solo detectar "rango historicamente estrecho" y no es sensible
# a pequenos cambios; el ajuste fino de la estrategia se hace via atr_period.
ATR_MEDIAN_WINDOW = 240

PARAM_SPACE = {
    "breakout_lookback": (8, 48, "int"),
    "atr_period": (8, 48, "int"),
    "exit_lookback": (4, 30, "int"),
    "max_bars": (10, 80, "int"),
    "trail_atr_mult": (0.5, 3.5, "float"),
}


def _london_hour(index):
    idx = index
    try:
        if idx.tz is None:
            idx_utc = idx.tz_localize("UTC", ambiguous="NaT", nonexistent="NaT")
        else:
            idx_utc = idx.tz_convert("UTC")
        london_idx = idx_utc.tz_convert("Europe/London")
        hours = pd.Series(london_idx.hour, index=index).astype(float)
    except Exception:
        # Si el indice no trae informacion de zona horaria utilizable,
        # se asume que ya viene en hora local de Londres.
        hours = pd.Series(index.hour, index=index).astype(float)
    return hours


def indicators(df, breakout_lookback, atr_period, exit_lookback, max_bars, trail_atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # Maximo de las ultimas `breakout_lookback` barras, SIN incluir la barra actual.
    prior_high_max = high.shift(1).rolling(breakout_lookback).max()

    # ATR(atr_period) clasico (True Range promedio simple), estrictamente causal.
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(atr_period).mean()

    # ATR de la barra ANTERIOR y su mediana movil (tambien causal, todo con shift(1)).
    atr_prev = atr.shift(1)
    atr_prev_median = atr_prev.rolling(ATR_MEDIAN_WINDOW).median()

    # Minimo de las ultimas `exit_lookback` barras, sin incluir la barra actual.
    exit_low_min = low.shift(1).rolling(exit_lookback).min()

    # Hora en zona horaria de Londres de cada barra.
    london_hour = _london_hour(df.index)
    in_london_window = (
        (london_hour >= LONDON_WINDOW_START_HOUR) & (london_hour < LONDON_WINDOW_END_HOUR)
    ).astype(int)

    breakout_up = (close > prior_high_max).astype(int)
    compression_ok = (atr_prev < atr_prev_median).astype(int)

    out = pd.DataFrame(index=df.index)
    out["prior_high_max"] = prior_high_max
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["atr_prev_median"] = atr_prev_median
    out["exit_low_min"] = exit_low_min
    out["london_hour"] = london_hour
    out["in_london_window"] = in_london_window
    out["breakout_up"] = breakout_up
    out["compression_ok"] = compression_ok
    return out


def generate_signals(df, breakout_lookback, atr_period, exit_lookback, max_bars, trail_atr_mult):
    ind = indicators(df, breakout_lookback, atr_period, exit_lookback, max_bars, trail_atr_mult)

    close = df["close"]
    high = df["high"]

    raw_entry = (
        (ind["breakout_up"] == 1)
        & (ind["in_london_window"] == 1)
        & (ind["compression_ok"] == 1)
    )
    exit_low_break = close < ind["exit_low_min"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    raw_entry_vals = raw_entry.to_numpy()
    exit_low_vals = exit_low_break.to_numpy()
    close_vals = close.to_numpy()
    high_vals = high.to_numpy()
    atr_vals = ind["atr"].to_numpy()

    in_position = False
    bars_in_trade = 0
    trade_high = -np.inf

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if high_vals[i] > trade_high:
                trade_high = high_vals[i]

            atr_i = atr_vals[i]
            trail_stop_hit = (not np.isnan(atr_i)) and (
                (trade_high - close_vals[i]) >= trail_atr_mult * atr_i
            )
            time_stop_hit = bars_in_trade >= max_bars
            low_break_hit = bool(exit_low_vals[i])

            if low_break_hit or time_stop_hit or trail_stop_hit:
                exits.iat[i] = True
                in_position = False
                bars_in_trade = 0
                trade_high = -np.inf
                continue

        if not in_position and bool(raw_entry_vals[i]):
            entries.iat[i] = True
            in_position = True
            bars_in_trade = 0
            trade_high = high_vals[i]

    return entries, exits