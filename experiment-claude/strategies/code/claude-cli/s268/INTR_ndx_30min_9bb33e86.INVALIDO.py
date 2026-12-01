import pandas as pd
import numpy as np
import math

# --- Constantes de diseño (no son parámetros libres: fijan la forma del
# patrón, no su agresividad/tamaño; cada una es un supuesto estructural
# razonable y estable) ---
ATR_N = 14          # ventana ATR
VOL_N = 20          # nº de ocurrencias históricas (mismo hueco horario) para la media de volumen
TREND_N = 100        # media larga de tendencia (~1-2 semanas en 30min)
VENTANA_BARS = 2     # nº de barras de 30min que definen "la última hora" de la sesión

PARAM_SPACE = {
    "entry_k": (0.3, 2.5, "float"),
    "mult_tics": (1.0, 3.0, "float"),
    "hold_bars": (2, 20, "int"),
    "take_k": (0.5, 4.0, "float"),
    "stop_k": (0.5, 4.0, "float"),
}


def _atr(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(ATR_N, min_periods=ATR_N).mean()


def _bars_from_close(df):
    # Posición de cada barra respecto al final de SU día de negociación,
    # calculada solo con información ya conocida (orden dentro del día).
    # 0 = última barra cerrada del día, 1 = penúltima, etc.
    day = df.index.normalize()
    grp_count = df.groupby(day)["close"].transform("count")
    pos_in_day = df.groupby(day).cumcount()
    return (grp_count - 1 - pos_in_day).astype(float)


def _vol_ma(df):
    # Media de volumen en el MISMO hueco horario del día, usando solo
    # ocurrencias PASADAS (shift(1) evita usar el propio volumen de la barra
    # actual o de días futuros).
    tod = pd.Series(df.index.time, index=df.index)
    return df.groupby(tod)["volume"].transform(
        lambda s: s.shift(1).rolling(VOL_N, min_periods=5).mean()
    )


def indicators(df, entry_k, mult_tics, hold_bars, take_k, stop_k):
    atr = _atr(df)
    d = (df["close"] - df["open"]) / atr.replace(0, np.nan)
    vol_ma = _vol_ma(df)
    vol_ratio = df["volume"] / vol_ma.replace(0, np.nan)
    trend_ma = df["close"].rolling(TREND_N, min_periods=TREND_N).mean()
    bars_from_close = _bars_from_close(df)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["displacement"] = d
    out["vol_ma"] = vol_ma
    out["vol_ratio"] = vol_ratio
    out["trend_ma"] = trend_ma
    out["bars_from_close"] = bars_from_close
    out["dist_to_trend"] = df["close"] - trend_ma
    out["take_level"] = df["close"] + take_k * atr
    out["stop_level"] = df["close"] - stop_k * atr
    return out


def generate_signals(df, entry_k, mult_tics, hold_bars, take_k, stop_k):
    ind = indicators(df, entry_k, mult_tics, hold_bars, take_k, stop_k)

    close = df["close"]
    atr = ind["atr"]

    in_final_window = ind["bars_from_close"] < VENTANA_BARS
    forced_drop = ind["displacement"] < -entry_k
    volume_spike = ind["vol_ratio"] > mult_tics
    uptrend = close > ind["trend_ma"]

    candidate = (
        in_final_window
        & forced_drop
        & volume_spike
        & uptrend
        & atr.notna()
        & (atr > 0)
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    atr_vals = atr.to_numpy()
    cand_vals = candidate.to_numpy()

    in_position = False
    entry_price = 0.0
    entry_atr = 0.0
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            price = close_vals[i]
            take_level = entry_price + take_k * entry_atr
            stop_level = entry_price - stop_k * entry_atr
            hit_take = price >= take_level
            hit_stop = price <= stop_level
            hit_hold = bars_held >= hold_bars
            if hit_take or hit_stop or hit_hold:
                exits.iat[i] = True
                in_position = False
                entry_price = 0.0
                entry_atr = 0.0
                bars_held = 0
        else:
            if cand_vals[i]:
                entries.iat[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                bars_held = 0

    # Si el histórico termina con una posición abierta, se cierra en la
    # última barra disponible (no se deja una operación sin salida).
    if in_position:
        exits.iat[n - 1] = True

    return entries, exits