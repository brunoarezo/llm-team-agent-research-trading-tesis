import pandas as pd
import numpy as np

PARAM_SPACE = {
    "overlap_hour": (11, 15, "int"),
    "hold_bars": (2, 6, "int"),
    "vol_lookback": (10, 30, "int"),
    "atr_period": (7, 21, "int"),
    "atr_k": (1.0, 4.0, "float"),
}


def indicators(df, overlap_hour, hold_bars, vol_lookback, atr_period, atr_k):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    hour = df.index.hour

    bar_return = close - open_

    # Volumen mediano histórico para esa misma hora del día (excluye la barra actual).
    vol_by_hour = volume.copy()
    vol_by_hour[hour != overlap_hour] = np.nan
    hour_median_vol = (
        vol_by_hour.shift(1)
        .rolling(window=vol_lookback * 24, min_periods=3)
        .median()
    )

    # Cierre de la sesión previa: último cierre disponible de una barra de hora
    # (overlap_hour - 1), es decir la barra inmediatamente anterior al inicio
    # de la ventana. Se toma el último valor conocido hasta la barra actual.
    prev_session_marker = close.copy()
    prev_session_marker[hour != ((overlap_hour - 1) % 24)] = np.nan
    prev_session_close = prev_session_marker.ffill()

    # ATR clásico (n barras) usando solo datos pasados/actuales.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["hour"] = hour
    out["volume"] = volume
    out["hour_median_vol"] = hour_median_vol
    out["prev_session_close"] = prev_session_close
    out["atr"] = atr
    out["is_overlap_start"] = (hour == overlap_hour).astype(int)
    return out


def generate_signals(df, overlap_hour, hold_bars, vol_lookback, atr_period, atr_k):
    ind = indicators(df, overlap_hour, hold_bars, vol_lookback, atr_period, atr_k)
    close = df["close"]
    open_ = df["open"]
    low = df["low"]
    n = len(df)

    is_overlap_start = ind["is_overlap_start"].astype(bool)
    positive_return = ind["bar_return"] > 0
    volume_confirm = ind["volume"] > ind["hour_median_vol"]
    above_prev_session = close > ind["prev_session_close"]

    entry_trigger = (
        is_overlap_start
        & positive_return
        & volume_confirm
        & above_prev_session
        & ind["hour_median_vol"].notna()
        & ind["prev_session_close"].notna()
    )

    # La entrada real se ejecuta en la apertura de la barra siguiente al disparo.
    entries = pd.Series(False, index=df.index)
    trigger_positions = np.flatnonzero(entry_trigger.to_numpy())
    entry_positions = trigger_positions[trigger_positions + 1 < n] + 1
    entries.iloc[entry_positions] = True

    atr = ind["atr"]
    exits = pd.Series(False, index=df.index)

    for pos in entry_positions:
        entry_price = open_.iloc[pos]
        entry_atr = atr.iloc[pos]
        if pd.isna(entry_atr):
            # Sin ATR disponible: salida forzada por tiempo únicamente.
            stop_price = -np.inf
        else:
            stop_price = entry_price - atr_k * entry_atr

        time_exit_pos = min(pos + hold_bars, n - 1)

        exit_pos = None
        for i in range(pos, time_exit_pos + 1):
            if i == pos:
                # No se evalúa stop en la propia barra de entrada.
                continue
            if low.iloc[i] <= stop_price:
                exit_pos = i
                break
        if exit_pos is None:
            exit_pos = time_exit_pos

        exits.iloc[exit_pos] = True

    return entries, exits