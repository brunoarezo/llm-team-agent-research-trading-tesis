import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "sweep_bars": (10, 100, "int"),
    "confirm_window": (2, 8, "int"),
    "stop_buffer": (0.3, 2.0, "float"),
    "max_hold": (6, 48, "int"),
}


def indicators(df, sweep_bars, confirm_window, stop_buffer, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Mínimo previo (sin incluir la barra actual) de las últimas sweep_bars barras.
    prior_low = low.shift(1).rolling(sweep_bars, min_periods=sweep_bars).min()

    # Barra de barrido: su mínimo marcó un nuevo mínimo de las sweep_bars previas.
    is_sweep_bar = low < prior_low

    # Volumen mediano móvil de las últimas 50 barras (sin la barra actual).
    median_vol_50 = volume.shift(1).rolling(50, min_periods=50).median()
    sweep_vol_ok = volume > median_vol_50

    sweep_valid = (is_sweep_bar & sweep_vol_ok).astype(float)

    # Para cada barra, guardamos el máximo y el mínimo de la última barra de barrido
    # válida dentro de la ventana de confirmación (sin mirar al futuro).
    sweep_high_level = pd.Series(np.nan, index=df.index)
    sweep_low_level = pd.Series(np.nan, index=df.index)

    sweep_high_vals = high.where(sweep_valid.astype(bool))
    sweep_low_vals = low.where(sweep_valid.astype(bool))

    # Propaga hacia adelante el último valor de barrido observado (ffill),
    # luego se exige que haya ocurrido dentro de confirm_window barras.
    last_sweep_high = sweep_high_vals.ffill()
    last_sweep_low = sweep_low_vals.ffill()

    # Índice (posición) de la última barra de barrido observada hasta el momento.
    idx_arr = np.arange(len(df))
    sweep_pos = pd.Series(np.where(sweep_valid.astype(bool), idx_arr, np.nan), index=df.index).ffill()
    bars_since_sweep = pd.Series(idx_arr, index=df.index) - sweep_pos

    atr_window = 24
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_window, min_periods=atr_window).mean()

    out = pd.DataFrame(index=df.index)
    out["prior_low"] = prior_low
    out["is_sweep_bar"] = is_sweep_bar.astype(float)
    out["sweep_vol_ok"] = sweep_vol_ok.astype(float)
    out["sweep_valid"] = sweep_valid
    out["last_sweep_high"] = last_sweep_high
    out["last_sweep_low"] = last_sweep_low
    out["bars_since_sweep"] = bars_since_sweep
    out["confirm_window"] = confirm_window
    out["atr"] = atr
    out["stop_level"] = last_sweep_low - stop_buffer * atr
    return out


def generate_signals(df, sweep_bars, confirm_window, stop_buffer, max_hold):
    ind = indicators(df, sweep_bars, confirm_window, stop_buffer, max_hold)
    close = df["close"]

    within_confirm = ind["bars_since_sweep"] <= confirm_window
    recovered_above_high = close > ind["last_sweep_high"]
    above_swept_low = close > ind["last_sweep_low"]
    has_sweep = ind["last_sweep_high"].notna() & ind["last_sweep_low"].notna()

    entries = (
        has_sweep
        & within_confirm
        & recovered_above_high
        & above_swept_low
    ).fillna(False)

    # Evitar entradas repetidas mientras sigue siendo válida la misma condición:
    # solo se entra en la barra donde se cruza por primera vez el máximo del barrido.
    entries = entries & ~entries.shift(1).fillna(False)

    stop_hit = close < ind["stop_level"]

    # bars_held: contador de barras transcurridas desde la última entrada (sin mirar futuro).
    entry_idx = pd.Series(np.where(entries, np.arange(len(df)), np.nan), index=df.index).ffill()
    bars_held = pd.Series(np.arange(len(df)), index=df.index) - entry_idx
    time_exit = bars_held >= max_hold

    exits = (stop_hit | time_exit).fillna(False)
    exits = exits & entry_idx.notna()

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits