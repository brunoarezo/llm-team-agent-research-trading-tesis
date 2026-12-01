import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "look_n": (10, 40, "int"),      # ventana para ATR medio, volumen medio y máximo de ruptura
    "exp_k": (1.0, 3.0, "float"),   # múltiplo de ATR que define "expansión de rango"
    "act_min": (0.8, 2.5, "float"), # volumen relativo mínimo que confirma cobertura detrás del movimiento
    "ma_n": (5, 30, "int"),         # periodo de la EMA de salida por pérdida de impulso
    "hold_bars": (5, 40, "int"),    # número máximo de barras en la operación
}


def indicators(df, look_n, exp_k, act_min, ma_n, hold_bars):
    # exp_k, act_min y hold_bars se usan como umbrales en generate_signals;
    # se declaran aquí igualmente para respetar la firma exigida.
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Promedios calculados con datos hasta t-1 (shift(1)) para que el umbral
    # de la barra t no incluya información de la propia barra t.
    atr_avg = tr.rolling(look_n, min_periods=look_n).mean().shift(1)
    vol_avg = volume.rolling(look_n, min_periods=look_n).mean().shift(1)
    vol_rel = volume / vol_avg

    rng = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / rng  # posición del cierre dentro del rango de la barra [0,1]

    # máximo de high de las look_n barras anteriores a t (excluye t)
    breakout_level = high.rolling(look_n, min_periods=look_n).max().shift(1)

    # EMA causal: cada valor usa solo el cierre actual y los anteriores
    ema_close = close.ewm(span=ma_n, adjust=False).mean()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr_avg"] = atr_avg
    out["vol_rel"] = vol_rel
    out["close_pos"] = close_pos
    out["breakout_level"] = breakout_level
    out["ema_close"] = ema_close
    return out


def generate_signals(df, look_n, exp_k, act_min, ma_n, hold_bars):
    ind = indicators(df, look_n, exp_k, act_min, ma_n, hold_bars)

    close = df["close"]
    low = df["low"]

    tr = ind["tr"]
    atr_avg = ind["atr_avg"]
    vol_rel = ind["vol_rel"]
    close_pos = ind["close_pos"]
    breakout_level = ind["breakout_level"]
    ema_close = ind["ema_close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_low = np.nan
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            atr_i = atr_avg.iloc[i]
            vr_i = vol_rel.iloc[i]
            cp_i = close_pos.iloc[i]
            bl_i = breakout_level.iloc[i]

            cond_expansion = pd.notna(atr_i) and tr.iloc[i] >= exp_k * atr_i
            cond_close_pos = pd.notna(cp_i) and cp_i >= (2.0 / 3.0)
            cond_breakout = pd.notna(bl_i) and close.iloc[i] > bl_i
            cond_activity = pd.notna(vr_i) and vr_i >= act_min

            if cond_expansion and cond_close_pos and cond_breakout and cond_activity:
                entries.iloc[i] = True
                in_position = True
                entry_low = low.iloc[i]
                bars_in_trade = 0
        else:
            bars_in_trade += 1

            cond_momentum_loss = close.iloc[i] < ema_close.iloc[i]
            cond_invalidation = close.iloc[i] < entry_low
            cond_time = bars_in_trade >= hold_bars

            if cond_momentum_loss or cond_invalidation or cond_time:
                exits.iloc[i] = True
                in_position = False
                entry_low = np.nan
                bars_in_trade = 0

    return entries, exits