import pandas as pd
import numpy as np

PARAM_SPACE = {
    "squeeze_win": (8, 40, "int"),
    "squeeze_pct": (0.10, 0.40, "float"),
    "breakout_bars": (5, 25, "int"),
    "hold_bars": (3, 20, "int"),
    "atr_stop": (0.5, 3.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, squeeze_win, squeeze_pct, breakout_bars, hold_bars, atr_stop):
    tr = _true_range(df)

    # ATR / TR medio sobre squeeze_win barras cerradas (no incluye la barra actual)
    tr_mean = tr.rolling(squeeze_win, min_periods=squeeze_win).mean()
    tr_mean_closed = tr_mean.shift(1)

    # Percentil del TR medio dentro de las últimas 500 barras (solo pasado)
    def _pct_rank(x):
        if np.isnan(x.iloc[-1]):
            return np.nan
        valid = x.dropna()
        if len(valid) < 2:
            return np.nan
        last = valid.iloc[-1]
        return (valid <= last).sum() / len(valid)

    tr_percentile = tr_mean_closed.rolling(500, min_periods=squeeze_win).apply(
        _pct_rank, raw=False
    )

    squeeze_active = tr_percentile <= squeeze_pct

    # Máximo de los highs de las últimas breakout_bars barras cerradas (excluye barra actual)
    rolling_high = df["high"].shift(1).rolling(breakout_bars, min_periods=breakout_bars).max()

    # Volumen medio de las últimas 50 barras cerradas (excluye barra actual)
    vol_mean_50 = df["volume"].shift(1).rolling(50, min_periods=50).mean()

    # ATR de squeeze_win para el stop (misma ventana, cerrado)
    atr_stop_series = tr.rolling(squeeze_win, min_periods=squeeze_win).mean().shift(1)

    breakout_close_above = (df["close"] > rolling_high).astype(float)
    volume_above_avg = (df["volume"] > vol_mean_50).astype(float)

    out = pd.DataFrame(
        {
            "true_range": tr,
            "tr_mean_closed": tr_mean_closed,
            "tr_percentile": tr_percentile,
            "squeeze_active": squeeze_active.astype(float),
            "rolling_high": rolling_high,
            "vol_mean_50": vol_mean_50,
            "atr_stop_series": atr_stop_series,
            "breakout_close_above": breakout_close_above,
            "volume_above_avg": volume_above_avg,
        },
        index=df.index,
    )
    return out


def generate_signals(df, squeeze_win, squeeze_pct, breakout_bars, hold_bars, atr_stop):
    ind = indicators(df, squeeze_win, squeeze_pct, breakout_bars, hold_bars, atr_stop)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    squeeze_active = ind["squeeze_active"].to_numpy(dtype=float)
    breakout_above = ind["breakout_close_above"].to_numpy(dtype=float)
    vol_above = ind["volume_above_avg"].to_numpy(dtype=float)
    atr_vals = ind["atr_stop_series"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)

    # Fin de la sesión europea: detectar último bar de cada día de trading
    idx = df.index
    if isinstance(idx, pd.DatetimeIndex):
        dates = idx.normalize()
        dates_arr = dates.to_numpy()
        is_last_of_day = np.zeros(n, dtype=bool)
        for i in range(n):
            if i == n - 1 or dates_arr[i] != dates_arr[i + 1]:
                is_last_of_day[i] = True
    else:
        is_last_of_day = np.zeros(n, dtype=bool)
        is_last_of_day[-1] = True

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0
    pending_entry = False

    for i in range(n):
        # Procesar entrada pendiente (abrir en apertura de la barra actual)
        if pending_entry and not in_position:
            in_position = True
            entry_price = close[i]  # aproximación: se usa el close de la barra de señal como referencia de riesgo
            entry_atr = atr_vals[i] if not np.isnan(atr_vals[i]) else atr_vals[i - 1] if i > 0 else np.nan
            bars_in_trade = 0
            entries.iloc[i] = True
            pending_entry = False

        if in_position:
            bars_in_trade += 1
            stop_level = entry_price - atr_stop * entry_atr if not np.isnan(entry_atr) else -np.inf
            hit_stop = close[i] < stop_level
            hit_hold = bars_in_trade >= hold_bars
            hit_session_end = is_last_of_day[i]

            if hit_stop or hit_hold or hit_session_end:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
                continue

        # Evaluar señal de ruptura para la próxima barra (solo si no hay posición abierta)
        if not in_position and not pending_entry:
            if (
                not np.isnan(squeeze_active[i])
                and squeeze_active[i] == 1.0
                and not np.isnan(breakout_above[i])
                and breakout_above[i] == 1.0
                and not np.isnan(vol_above[i])
                and vol_above[i] == 1.0
            ):
                pending_entry = True

    return entries, exits