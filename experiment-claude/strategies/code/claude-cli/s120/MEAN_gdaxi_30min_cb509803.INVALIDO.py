import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_period": (10, 80, "int"),      # ventana del ATR (barras de 30min), centrado en 48 (~1 dia)
    "gap_min": (0.1, 1.5, "float"),     # hueco bajista minimo exigido, en unidades de ATR
    "hold_bars": (2, 12, "int"),        # barras de 30min maximas en la posicion
    "stop_atr": (0.5, 3.0, "float"),    # distancia del stop bajo el minimo de la barra de apertura, en ATR
}


def _cierre_previo(df):
    """Cierre de la ultima barra antes de las 20:00 UTC del dia de sesion anterior,
    propagado a todas las barras del dia siguiente. Solo mira hacia atras."""
    idx = df.index
    dates = np.array(idx.date)
    before_20 = idx.hour < 20

    closes_before_20 = df["close"].where(before_20)
    eod_por_dia = closes_before_20.groupby(dates).last()
    eod_por_dia = eod_por_dia.sort_index()
    prev_eod_por_dia = eod_por_dia.shift(1)  # dia de sesion anterior, no el futuro

    mapa = prev_eod_por_dia.to_dict()
    cierre_previo = pd.Series(dates, index=idx).map(mapa)
    return cierre_previo


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    return atr


def indicators(df, atr_period, gap_min, hold_bars, stop_atr):
    idx = df.index

    cierre_previo = _cierre_previo(df)
    atr = _atr(df, atr_period)
    atr_prev = atr.shift(1)  # ATR conocido antes de que empiece la barra de apertura

    is_open_bar = (idx.hour == 7) & (idx.minute == 0)
    is_open_bar = pd.Series(is_open_bar, index=idx)

    denom = atr_prev.replace(0, np.nan)
    hueco = (df["open"] - cierre_previo) / denom
    hueco = hueco.replace([np.inf, -np.inf], np.nan)

    cond_gap = hueco < -gap_min
    cond_absorcion = (df["close"] > df["open"]) & (df["close"] < cierre_previo)

    senal_apertura = (is_open_bar & cond_gap.fillna(False) & cond_absorcion.fillna(False))

    out = pd.DataFrame(index=idx)
    out["cierre_previo"] = cierre_previo
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["hueco"] = hueco
    out["is_open_bar"] = is_open_bar
    out["cond_gap"] = cond_gap.fillna(False)
    out["cond_absorcion"] = cond_absorcion.fillna(False)
    out["senal_apertura"] = senal_apertura.fillna(False)

    return out


def generate_signals(df, atr_period, gap_min, hold_bars, stop_atr):
    ind = indicators(df, atr_period, gap_min, hold_bars, stop_atr)

    entries = ind["senal_apertura"].shift(1).fillna(False).astype(bool)

    n = len(df)
    idx = df.index
    hours = idx.hour

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    cierre_previo = ind["cierre_previo"].to_numpy()
    atr_prev = ind["atr_prev"].to_numpy()
    entries_arr = entries.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    target = np.nan
    stop_level = np.nan
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            hit_target = high[i] >= target if not np.isnan(target) else False
            hit_stop = low[i] <= stop_level if not np.isnan(stop_level) else False
            time_exceeded = bars_since_entry >= hold_bars
            forced_close = hours[i] >= 15

            if hit_target or hit_stop or time_exceeded or forced_close:
                exits_arr[i] = True
                in_position = False
                target = np.nan
                stop_level = np.nan
                bars_since_entry = 0

        if not in_position and entries_arr[i]:
            ref_idx = i - 1 if i > 0 else i
            ref_target = cierre_previo[ref_idx]
            ref_atr = atr_prev[ref_idx]
            ref_low = low[ref_idx]

            if not (np.isnan(ref_target) or np.isnan(ref_atr)):
                target = ref_target
                stop_level = ref_low - stop_atr * ref_atr
                bars_since_entry = 0
                in_position = True

    exits = pd.Series(exits_arr, index=idx)

    return entries, exits