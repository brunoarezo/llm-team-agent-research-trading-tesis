import numpy as np
import pandas as pd

# Periodo fijo (no es parámetro libre porque el enunciado lo fija en "n~24"
# como ventana de referencia para ATR y volumen; no se optimiza).
N_REF = 24

PARAM_SPACE = {
    "p": (1, 6, "int"),          # nº de barras cerradas hacia atrás donde se busca la penetración de L
    "d_max": (0.1, 2.0, "float"),  # profundidad máxima de penetración permitida, en múltiplos de ATR
    "v_mult": (1.0, 4.0, "float"), # múltiplo de la mediana de volumen que define "cascada"
    "h": (3, 16, "int"),          # barras máximas en el trade antes de cierre forzoso
    "s": (0.2, 2.0, "float"),      # múltiplo de ATR para la invalidación (stop) por debajo de L
}


def indicators(df, p, d_max, v_mult, h, s):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # --- Nivel de referencia: mínimo (L) y rango (R) de la sesión (día natural
    # UTC) PREVIA, ya cerrada por completo. Se agrega a diario y se desplaza
    # un día para no usar ninguna barra del día en curso. ---
    daily_low = low.resample("1D").min()
    daily_high = high.resample("1D").max()
    prev_day_low = daily_low.shift(1)
    prev_day_range = daily_high.shift(1) - daily_low.shift(1)

    day_key = pd.DatetimeIndex(df.index).floor("D")
    L = pd.Series(np.asarray(day_key.map(prev_day_low), dtype=float), index=df.index)
    R = pd.Series(np.asarray(day_key.map(prev_day_range), dtype=float), index=df.index)

    # --- ATR (rango verdadero medio) sobre las últimas N_REF barras cerradas,
    # incluida la barra actual (ya cerrada en el momento de evaluarla). ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(N_REF, min_periods=N_REF).mean()

    # --- Mediana de volumen de referencia: usa solo barras ESTRICTAMENTE
    # anteriores (shift(1)) para no comparar el volumen de la barra contra
    # una mediana que la incluye a ella misma. ---
    vol_median_prev = volume.rolling(N_REF, min_periods=N_REF).median().shift(1)
    vol_ratio = volume / vol_median_prev

    # --- Penetración del mínimo de la sesión previa en las últimas p+1
    # barras cerradas (la actual y las p anteriores). ---
    low_min_recent = low.rolling(p + 1, min_periods=p + 1).min()
    depth = L - low_min_recent  # >0 si hubo penetración por debajo de L

    penetrated = (low_min_recent < L).fillna(False)
    close_above_L = (close > L).fillna(False)
    depth_ok = (depth <= d_max * atr).fillna(False)

    vol_spike_bar = (volume > (v_mult * vol_median_prev)).fillna(False)
    vol_spike_recent = (
        vol_spike_bar.rolling(p + 1, min_periods=p + 1).max().astype(bool)
    )

    valid_data = L.notna() & atr.notna() & vol_median_prev.notna()

    entry_condition = (
        penetrated & close_above_L & depth_ok & vol_spike_recent & valid_data
    )

    out = pd.DataFrame(
        {
            "L": L,
            "R": R,
            "atr": atr,
            "low_min_recent": low_min_recent,
            "depth": depth,
            "vol_median_prev": vol_median_prev,
            "vol_ratio": vol_ratio,
            "penetrated": penetrated,
            "close_above_L": close_above_L,
            "depth_ok": depth_ok,
            "vol_spike_recent": vol_spike_recent,
            "entry_condition": entry_condition,
        },
        index=df.index,
    )
    return out


def generate_signals(df, p, d_max, v_mult, h, s):
    ind = indicators(df, p, d_max, v_mult, h, s)

    n_bars = len(df)
    entries = pd.Series(False, index=df.index, dtype=bool)
    exits = pd.Series(False, index=df.index, dtype=bool)

    cond = ind["entry_condition"].to_numpy()
    L_vals = ind["L"].to_numpy(dtype=float)
    R_vals = ind["R"].to_numpy(dtype=float)
    atr_vals = ind["atr"].to_numpy(dtype=float)

    high = df["high"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)

    in_position = False
    bars_in_trade = 0
    target = np.nan
    stop = np.nan

    # Recorrido secuencial: es intrínsecamente dependiente de la trayectoria
    # (hay que recordar el nivel L, el objetivo y el stop de la operación
    # abierta, y contar barras transcurridas). No se usa ningún dato futuro:
    # en cada paso t solo se leen valores de índice <= t, y la señal de
    # entrada evaluada en t-1 (barra ya cerrada) dispara la entrada en la
    # apertura de la barra t.
    for t in range(1, n_bars):
        if in_position:
            bars_in_trade += 1
            hit_target = high[t] >= target
            hit_stop = close[t] < stop
            hit_time = bars_in_trade >= h
            if hit_target or hit_stop or hit_time:
                exits.iloc[t] = True
                in_position = False
                bars_in_trade = 0
        else:
            # No abrir una nueva posición mientras haya otra viva: como
            # mucho una posición simultánea por nivel L.
            if cond[t - 1]:
                entries.iloc[t] = True
                in_position = True
                bars_in_trade = 0
                entry_L = L_vals[t - 1]
                entry_R = R_vals[t - 1]
                entry_atr = atr_vals[t - 1]
                target = entry_L + 0.5 * entry_R
                stop = entry_L - s * entry_atr

    return entries, exits