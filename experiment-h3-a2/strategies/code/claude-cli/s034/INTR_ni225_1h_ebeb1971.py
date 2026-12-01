import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "umbral_gap": (0.3, 3.0, "float"),
    "hold_bars": (2, 12, "int"),
    "caida_libre_mult": (0.0, 1.5, "float"),
}


def indicators(df, n_atr, umbral_gap, hold_bars, caida_libre_mult):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Close de la barra anterior (cierre de la última barra de la sesión previa
    # cuando estamos en la primera barra de una sesión nueva).
    prev_close = close.shift(1)

    # True range y ATR calculados solo con información ya cerrada.
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    # Se desplaza una barra más para asegurar que el ATR usado en la barra t
    # solo contiene barras cerradas ANTES de t (nunca la propia barra t).
    atr_prev = atr.shift(1)

    # Primera barra de cada sesión: cambia la fecha del índice respecto a la
    # barra anterior (proxy de "arranque de la sesión de Tokio tras el hueco
    # nocturno" cuando los datos solo cubren horas de mercado).
    date_ser = pd.Series(df.index.date, index=df.index)
    session_start = (date_ser != date_ser.shift(1)).astype(int)
    if len(session_start) > 0:
        session_start.iloc[0] = 0

    # Gap normalizado por volatilidad, medido con datos disponibles al abrir
    # la barra (open de esta barra vs close de la sesión previa).
    gap = (open_ - prev_close) / atr_prev

    # Umbral de "caída libre": el close de la barra de apertura no puede caer
    # por debajo de su propio open menos un margen en unidades de ATR.
    freefall_threshold = open_ - caida_libre_mult * atr_prev

    out = pd.DataFrame(
        {
            "atr_prev": atr_prev,
            "gap": gap,
            "session_start": session_start,
            "prev_close": prev_close,
            "freefall_threshold": freefall_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_atr, umbral_gap, hold_bars, caida_libre_mult):
    ind = indicators(df, n_atr, umbral_gap, hold_bars, caida_libre_mult)

    atr_prev = ind["atr_prev"].to_numpy()
    gap = ind["gap"].to_numpy()
    session_start = ind["session_start"].to_numpy().astype(bool)
    prev_close = ind["prev_close"].to_numpy()
    freefall_threshold = ind["freefall_threshold"].to_numpy()

    open_arr = df["open"].to_numpy()
    close_arr = df["close"].to_numpy()
    low_arr = df["low"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_low = np.nan
    target_close = np.nan
    bars_in_pos = 0

    for i in range(n):
        if not in_pos:
            valid = (
                session_start[i]
                and not np.isnan(gap[i])
                and not np.isnan(freefall_threshold[i])
                and atr_prev[i] > 0
            )
            if valid:
                gap_bajista = gap[i] <= -umbral_gap
                no_caida_libre = close_arr[i] >= freefall_threshold[i]
                if gap_bajista and no_caida_libre:
                    entries[i] = True
                    in_pos = True
                    entry_low = low_arr[i]
                    target_close = prev_close[i]
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            hit_stop = close_arr[i] < entry_low
            hit_target = (not np.isnan(target_close)) and close_arr[i] >= target_close
            hit_time = bars_in_pos >= hold_bars
            if hit_stop or hit_target or hit_time:
                exits[i] = True
                in_pos = False
                entry_low = np.nan
                target_close = np.nan
                bars_in_pos = 0

    entries_ser = pd.Series(entries, index=df.index)
    exits_ser = pd.Series(exits, index=df.index)
    return entries_ser, exits_ser