import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (20, 100, "int"),       # SMA que define la tendencia de fondo
    "max_n": (10, 50, "int"),        # ventana para el máximo reciente (referencia del retroceso)
    "atr_n": (7, 30, "int"),         # periodo del ATR usado para medir el retroceso
    "retro_mult": (0.5, 3.0, "float"),  # múltiplo de ATR que define un retroceso "comprable"
    "hold_max": (5, 60, "int"),      # barras máximas en la posición antes de salir por tiempo
}


def indicators(df, sma_n, max_n, atr_n, retro_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Tendencia de plazo largo: SMA sobre cierres pasados y actual (causal)
    sma = close.rolling(sma_n).mean()
    trend_intact = (close > sma).astype(float)

    # Máximo reciente (referencia del retroceso), solo con datos hasta la barra actual
    rolling_high = high.rolling(max_n).max()

    # ATR causal (usa el cierre previo, nunca futuro)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    # Retroceso medido en múltiplos de ATR desde el máximo reciente
    retracement = (rolling_high - close) / atr

    out = pd.DataFrame(
        {
            "sma": sma,
            "atr": atr,
            "rolling_high": rolling_high,
            "retracement": retracement,
            "trend_intact": trend_intact,
        },
        index=df.index,
    )
    return out


def generate_signals(df, sma_n, max_n, atr_n, retro_mult, hold_max):
    ind = indicators(df, sma_n, max_n, atr_n, retro_mult, hold_max)

    close_vals = df["close"].values
    sma_vals = ind["sma"].values
    rh_vals = ind["rolling_high"].values
    retro_vals = ind["retracement"].values
    trend_vals = ind["trend_intact"].values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    target = np.nan
    bars_held = 0

    for i in range(n):
        # Sin datos suficientes todavía (calentamiento de indicadores)
        if np.isnan(retro_vals[i]) or np.isnan(sma_vals[i]) or np.isnan(rh_vals[i]):
            continue

        if in_position:
            bars_held += 1
            hit_target = close_vals[i] >= target
            lost_trend = close_vals[i] < sma_vals[i]
            timed_out = bars_held >= hold_max

            if hit_target or lost_trend or timed_out:
                exits.iloc[i] = True
                in_position = False
                target = np.nan
                bars_held = 0
        else:
            trend_ok = trend_vals[i] > 0.5
            deep_retracement = retro_vals[i] > retro_mult

            if trend_ok and deep_retracement:
                entries.iloc[i] = True
                in_position = True
                target = rh_vals[i]
                bars_held = 0

    return entries, exits