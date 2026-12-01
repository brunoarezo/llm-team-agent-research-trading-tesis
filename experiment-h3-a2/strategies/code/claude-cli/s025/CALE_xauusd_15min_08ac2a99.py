import pandas as pd
import numpy as np

# Constantes estructurales del mercado (no son parámetros libres de optimización,
# son convenciones horarias fijas del calendario de sesiones, en UTC).
LONDON_OPEN_HOUR = 8      # apertura de la sesión de Londres
EUROPEAN_CLOSE_HOUR = 17  # cierre forzoso de la sesión europea, mismo día

PARAM_SPACE = {
    "range_hours": (4.0, 14.0, "float"),        # ventana previa a Londres usada para el rango asiático
    "atr_len": (5, 30, "int"),                  # periodo del ATR de 15min
    "break_mult": (0.1, 2.0, "float"),          # umbral de ruptura en múltiplos de ATR
    "break_mult_target": (0.5, 3.0, "float"),   # objetivo en múltiplos de la amplitud del rango asiático
    "entry_window": (1.0, 6.0, "float"),        # horas tras la apertura de Londres en que se permite entrar
}


def _build_state(df, range_hours, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    idx = df.index

    # --- ATR causal (solo usa barras pasadas y la actual) ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    # --- Detectar la primera barra de cada día con hora >= apertura de Londres ---
    day_key = pd.Series(idx.date, index=idx)
    after_open = pd.Series(idx.hour >= LONDON_OPEN_HOUR, index=idx)
    prev_after_open = after_open.groupby(day_key).shift(1)
    is_london_open_bar = after_open & (~prev_after_open.fillna(False).astype(bool))

    # --- Rango asiático: rolling de ventana temporal (estrictamente causal: en cada
    # barra usa solo datos con timestamp <= la barra actual), congelado en el
    # instante de apertura de Londres y propagado hacia adelante (ffill, nunca
    # hacia atrás) durante el resto del día. Esto evita cualquier fuga de futuro. ---
    window = pd.Timedelta(hours=range_hours)
    rolling_high = high.rolling(window).max()
    rolling_low = low.rolling(window).min()

    asian_high = rolling_high.where(is_london_open_bar).ffill()
    asian_low = rolling_low.where(is_london_open_bar).ffill()

    # --- Instante de apertura de Londres de la sesión vigente, propagado hacia
    # adelante (causal) ---
    idx_series = pd.Series(idx, index=idx)
    london_open_time = idx_series.where(is_london_open_bar).ffill()
    hours_since_open = (idx_series - london_open_time).dt.total_seconds() / 3600.0

    forced_exit_time = london_open_time.dt.normalize() + pd.Timedelta(
        hours=EUROPEAN_CLOSE_HOUR
    )

    return {
        "atr": atr,
        "asian_high": asian_high,
        "asian_low": asian_low,
        "hours_since_open": hours_since_open,
        "forced_exit_time": forced_exit_time,
    }


def indicators(df, range_hours, atr_len, break_mult, break_mult_target, entry_window):
    close = df["close"]
    volume = df["volume"]

    st = _build_state(df, range_hours, atr_len)
    atr = st["atr"]
    asian_high = st["asian_high"]
    asian_low = st["asian_low"]
    hours_since_open = st["hours_since_open"]
    forced_exit_time = st["forced_exit_time"]

    breakout_level = asian_high + break_mult * atr
    stop_level = (asian_high + asian_low) / 2.0
    range_amplitude = asian_high - asian_low

    # Mediana causal de volumen de las últimas 20 barras (incluye la actual, no futuras)
    vol_med20 = volume.rolling(20, min_periods=20).median()

    raw_breakout = (
        close.notna()
        & asian_high.notna()
        & atr.notna()
        & vol_med20.notna()
        & (close > breakout_level)
        & (hours_since_open >= 0)
        & (hours_since_open <= entry_window)
        & (volume > vol_med20)
    )

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["asian_high"] = asian_high
    out["asian_low"] = asian_low
    out["breakout_level"] = breakout_level
    out["stop_level"] = stop_level
    out["range_amplitude"] = range_amplitude
    out["hours_since_open"] = hours_since_open
    out["vol_med20"] = vol_med20
    out["forced_exit_time"] = forced_exit_time
    out["raw_breakout"] = raw_breakout.astype(float)
    return out


def generate_signals(df, range_hours, atr_len, break_mult, break_mult_target, entry_window):
    ind = indicators(df, range_hours, atr_len, break_mult, break_mult_target, entry_window)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    idx = df.index
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()

    stop_level = ind["stop_level"].to_numpy()
    range_amp = ind["range_amplitude"].to_numpy()
    raw_breakout = ind["raw_breakout"].to_numpy().astype(bool)
    forced_exit = ind["forced_exit_time"].to_numpy()

    in_position = False
    entry_stop = np.nan
    entry_target = np.nan
    entry_forced_exit = None

    for i in range(n):
        if not in_position:
            if raw_breakout[i]:
                entries.iloc[i] = True
                in_position = True
                entry_stop = stop_level[i]
                entry_target = close[i] + break_mult_target * range_amp[i]
                entry_forced_exit = forced_exit[i]
        else:
            hit_stop = low[i] <= entry_stop
            hit_target = high[i] >= entry_target
            hit_time = idx[i] >= entry_forced_exit
            if hit_stop or hit_target or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_stop = np.nan
                entry_target = np.nan
                entry_forced_exit = None

    return entries, exits