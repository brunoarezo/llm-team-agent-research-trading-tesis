import numpy as np
import pandas as pd

PARAM_SPACE = {
    "range_period": (20, 100, "int"),
    "range_mult": (1.2, 4.0, "float"),
    "collapse_period": (2, 10, "int"),
    "collapse_mult": (0.2, 0.8, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df, range_period, range_mult, collapse_period, collapse_mult, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Rango de barra y posición del cierre dentro del rango
    rng = high - low
    rng_sma = rng.rolling(range_period, min_periods=range_period).mean()
    rng_safe = rng.replace(0, np.nan)
    pos = (close - low) / rng_safe

    # Barra de choque: rango muy superior al habitual, cierre centrado
    shock = (rng > range_mult * rng_sma) & (pos > 0.35) & (pos < 0.65)
    shock = shock.fillna(False)

    # Posición entera de cada barra, para medir distancia desde el último choque
    bar_num = pd.Series(np.arange(len(df)), index=df.index, dtype=float)
    last_shock_bar_num = bar_num.where(shock).ffill()
    bars_since_shock = bar_num - last_shock_bar_num

    # Valores de referencia del último choque (solo se propagan hacia adelante)
    last_shock_high = high.where(shock).ffill()
    last_shock_low = low.where(shock).ffill()
    last_shock_close = close.where(shock).ffill()
    last_shock_volume = volume.where(shock).ffill()

    # Actividad de tics/volumen reciente (trailing, sin fuga de futuro)
    vol_sma_recent = volume.rolling(collapse_period, min_periods=collapse_period).mean()

    out = pd.DataFrame(index=df.index)
    out["rng"] = rng
    out["rng_sma"] = rng_sma
    out["pos"] = pos
    out["shock"] = shock.astype(int)
    out["bars_since_shock"] = bars_since_shock
    out["last_shock_high"] = last_shock_high
    out["last_shock_low"] = last_shock_low
    out["last_shock_close"] = last_shock_close
    out["last_shock_volume"] = last_shock_volume
    out["vol_sma_recent"] = vol_sma_recent
    out["max_hold"] = max_hold
    return out


def generate_signals(df, range_period, range_mult, collapse_period, collapse_mult, max_hold):
    ind = indicators(df, range_period, range_mult, collapse_period, collapse_mult, max_hold)
    close = df["close"]

    # Al menos una barra después del choque (j >= 1)
    after_shock = ind["bars_since_shock"] >= 1
    has_shock = ind["last_shock_high"].notna()

    # Colapso de actividad respecto al volumen de la barra de choque
    collapse_cond = ind["vol_sma_recent"] < collapse_mult * ind["last_shock_volume"]

    # Cierre actual no ha superado el cierre del choque (sigue "abajo")
    close_cond = close <= ind["last_shock_close"]

    entries = after_shock & has_shock & collapse_cond & close_cond
    entries = entries.fillna(False).astype(bool)

    take_profit = close > ind["last_shock_high"]
    stop_loss = close < ind["last_shock_low"]
    time_exit = ind["bars_since_shock"] >= max_hold

    exits = (take_profit | stop_loss | time_exit)
    exits = exits.fillna(False).astype(bool)

    return entries, exits