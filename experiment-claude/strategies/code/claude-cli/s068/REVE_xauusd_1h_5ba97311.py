import pandas as pd
import numpy as np

# Horas fijas (UTC) que definen las sesiones. No son "parámetros libres" porque
# describen la microestructura del mercado (horarios de sesión), no un umbral
# de trading a optimizar; se mantienen constantes para no exceder el límite de 5.
US_START_HOUR = 13      # apertura de referencia de la sesión americana (spot)
US_END_HOUR = 21        # a partir de aquí ya se considera cerrada la sesión americana
ASIA_START_HOUR = 0     # inicio de la ventana asiática amplia
ASIA_WINDOW_WIDTH = 7   # ventana asiática = [0h, 7h] UTC (Tokio/Shanghái/fixing)
ATR_PERIOD = 14

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),        # barras para estimar la vol horaria de referencia
    "caida_z": (0.3, 3.0, "float"),  # umbral de caída (en desv. típicas) exigido a EE.UU.
    "trend_n": (20, 300, "int"),     # media móvil de largo plazo para el filtro de régimen
    "hold_bars": (4, 48, "int"),     # barras que se mantiene la posición
    "stop_atr": (0.5, 4.0, "float"), # stop en múltiplos de ATR(14)
}


def indicators(df, vol_n, caida_z, trend_n, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    hour = df.index.hour

    # --- Retorno de la sesión americana previa, calculado de forma 100% causal ---
    # close_us_first: close de la barra de las 13:00 UTC, propagado hacia adelante
    #   (ffill solo usa valores pasados: es válido, no es look-ahead).
    # close_us_last: close de la última barra de la sesión US (13:00-20:00 UTC),
    #   se va actualizando barra a barra mientras dura la sesión y luego queda
    #   "congelado" (ffill) durante el resto del día y la sesión asiática siguiente.
    # Al no usar groupby por fecha de calendario, la ventana asiática de madrugada
    # (horas 0-7 UTC) automáticamente hereda el ret_us de la sesión US del DÍA
    # ANTERIOR (que ya cerró, por tanto es pasado real), nunca del mismo día
    # calendario en curso -> se elimina el look-ahead del intento previo.
    mask_us_start = hour == US_START_HOUR
    mask_us_session = (hour >= US_START_HOUR) & (hour < US_END_HOUR)

    close_us_first = close.where(mask_us_start).ffill()
    close_us_last = close.where(mask_us_session).ffill()

    ret_us = close_us_last / close_us_first - 1.0

    # --- Normalización por volatilidad horaria reciente (estrictamente causal) ---
    returns = close.pct_change()
    vol_hourly = returns.rolling(vol_n, min_periods=vol_n).std()
    vol_hourly_safe = vol_hourly.where(vol_hourly > 0.0)

    ret_us_z = ret_us / vol_hourly_safe

    # --- Filtro de régimen: media móvil de largo plazo (causal) ---
    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()

    # --- ATR(14) causal ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(ATR_PERIOD, min_periods=ATR_PERIOD).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_us"] = ret_us
    out["vol_hourly"] = vol_hourly
    out["ret_us_z"] = ret_us_z
    out["sma_trend"] = sma_trend
    out["atr"] = atr
    return out


def generate_signals(df, vol_n, caida_z, trend_n, hold_bars, stop_atr):
    ind = indicators(df, vol_n, caida_z, trend_n, hold_bars, stop_atr)

    close = df["close"]
    low = df["low"]
    hour = df.index.hour

    in_asia_window = (hour >= ASIA_START_HOUR) & (hour <= ASIA_START_HOUR + ASIA_WINDOW_WIDTH)
    weak_us = ind["ret_us_z"] < -caida_z
    uptrend = close > ind["sma_trend"]

    raw_entry = (in_asia_window & weak_us & uptrend).fillna(False)

    # Máximo una entrada por día: se queda solo con el primer True de cada
    # fecha de calendario. groupby+cumsum respeta el orden cronológico dentro
    # de cada grupo, por lo que en la barra t solo se usa lo ocurrido hasta t.
    day = pd.Series(df.index.date, index=df.index)
    cum_in_day = raw_entry.astype(int).groupby(day).cumsum()
    entries = raw_entry & (cum_in_day == 1)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    atr_vals = ind["atr"].to_numpy()
    close_vals = close.to_numpy()
    low_vals = low.to_numpy()

    entry_positions = np.flatnonzero(entries.to_numpy())
    for i in entry_positions:
        entry_price = close_vals[i]
        atr_i = atr_vals[i]
        stop_price = entry_price - stop_atr * atr_i if not np.isnan(atr_i) else -np.inf

        last_j = min(i + hold_bars, n - 1)
        exit_pos = last_j
        for j in range(i + 1, last_j + 1):
            if low_vals[j] <= stop_price:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits