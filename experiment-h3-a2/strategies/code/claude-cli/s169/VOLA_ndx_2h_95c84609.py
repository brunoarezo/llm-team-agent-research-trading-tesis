import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "N_c": (10, 40, "int"),        # ventana de contraccion / niveles de ruptura (barras de 2h)
    "N_p": (50, 250, "int"),       # ventana historica para el percentil de volatilidad
    "p": (10.0, 40.0, "float"),    # percentil maximo de ATR que define "compresion"
    "m": (1.0, 3.0, "float"),      # multiplo de volumen medio exigido en la ruptura
    "s_atr": (1.0, 4.0, "float"),  # multiplo de ATR(14) para el stop de salida
}

_HOLD_MAX_BARS = 120  # limite temporal fijo de la operacion (no es parametro libre)
_ATR_PERIOD = 14       # periodo fijo del ATR usado para el stop


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, N_c, N_p, p, m, s_atr):
    close = df["close"]
    volume = df["volume"]

    tr = _true_range(df)

    # ATR corto (ventana de contraccion, incluye la barra actual) y ATR de referencia para el stop.
    atr_nc = tr.rolling(N_c).mean()
    atr14 = tr.rolling(_ATR_PERIOD).mean()

    # Percentil causal del ATR corto dentro de las ultimas N_p barras (incluye la barra actual en la ventana).
    def _pct_rank(w):
        last = w[-1]
        if np.isnan(last):
            return np.nan
        valid = w[~np.isnan(w)]
        if valid.size == 0:
            return np.nan
        return 100.0 * (valid <= last).mean()

    atr_percentile = atr_nc.rolling(N_p).apply(_pct_rank, raw=True)

    # Niveles de ruptura: extremos de las N_c barras cerradas ANTERIORES a la actual.
    prior_high = close.shift(1).rolling(N_c).max()
    prior_low = close.shift(1).rolling(N_c).min()

    # Volumen promedio de las N_c barras cerradas anteriores.
    vol_avg = volume.shift(1).rolling(N_c).mean()

    # Estado de compresion evaluado con el percentil de la barra ANTERIOR (antes de la expansion de la ruptura).
    compression_state = atr_percentile.shift(1)
    is_compressed = compression_state <= p

    breakout_up = close > prior_high
    vol_confirm = volume > (m * vol_avg)

    stop_distance = s_atr * atr14

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr_nc": atr_nc,
            "atr14": atr14,
            "atr_percentile": atr_percentile,
            "compression_state": compression_state,
            "is_compressed": is_compressed,
            "prior_high": prior_high,
            "prior_low": prior_low,
            "vol_avg": vol_avg,
            "breakout_up": breakout_up,
            "vol_confirm": vol_confirm,
            "stop_distance": stop_distance,
        },
        index=df.index,
    )
    return out


def generate_signals(df, N_c, N_p, p, m, s_atr):
    ind = indicators(df, N_c, N_p, p, m, s_atr)

    close = df["close"].values
    is_compressed = ind["is_compressed"].fillna(False).values
    breakout_up = ind["breakout_up"].fillna(False).values
    vol_confirm = ind["vol_confirm"].fillna(False).values
    prior_low = ind["prior_low"].values
    atr14 = ind["atr14"].values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1

            atr_i = atr14[i]
            has_stop = not np.isnan(atr_i) and not np.isnan(entry_price)
            stop_price = entry_price - s_atr * atr_i if has_stop else -np.inf

            pl_i = prior_low[i]
            broke_low = (not np.isnan(pl_i)) and (close[i] < pl_i)
            hit_stop = has_stop and (close[i] < stop_price)
            time_out = bars_held >= _HOLD_MAX_BARS

            if broke_low or hit_stop or time_out:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                bars_held = 0
                continue

        if not in_position:
            if is_compressed[i] and breakout_up[i] and vol_confirm[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close[i]
                bars_held = 0

    return entries, exits