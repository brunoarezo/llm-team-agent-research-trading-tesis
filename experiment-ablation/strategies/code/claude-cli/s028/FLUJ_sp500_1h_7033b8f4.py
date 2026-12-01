import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_period": (10, 30, "int"),      # ventana del ATR de 1h usado para normalizar el retorno intradía y el stop
    "k_entry": (0.75, 2.5, "float"),    # umbral de caída anormal (en unidades de ATR) para disparar la entrada
    "sma_period": (100, 300, "int"),    # media móvil de régimen (filtro de tendencia alcista de fondo)
    "k_stop": (0.75, 2.5, "float"),     # distancia del stop en unidades de ATR
}


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_period, min_periods=atr_period).mean()


def _session_open_close(df):
    # Close de la primera barra de cada día natural (aprox. 13:30 UTC,
    # apertura del contado americano). Al usar "first" dentro de cada día,
    # el valor solo depende de barras que ya ocurrieron ese mismo día:
    # para la propia barra de apertura es su propio close (nada futuro);
    # para las barras posteriores del día es un valor ya conocido (pasado).
    day = pd.Series(df.index.date, index=df.index)
    return df.groupby(day)["close"].transform("first")


def _hour_minute_flags(df):
    hours = df.index.hour
    # barra de apertura de sesión (~13:30 UTC) y barra de cierre (~20:00 UTC)
    is_open_bar = hours == 13
    is_close_bar = hours == 20
    return is_open_bar, is_close_bar


def indicators(df, atr_period, k_entry, sma_period, k_stop):
    atr = _atr(df, atr_period)
    sma = df["close"].rolling(sma_period, min_periods=sma_period).mean()
    open_close = _session_open_close(df)
    is_open_bar, is_close_bar = _hour_minute_flags(df)

    atr_safe = atr.replace(0.0, np.nan)
    r = (df["close"] - open_close) / atr_safe

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["sma"] = sma
    out["session_open_close"] = open_close
    out["r_intradia"] = r
    out["is_open_bar"] = is_open_bar.astype(int)
    out["is_close_bar"] = is_close_bar.astype(int)
    out["k_entry_umbral"] = -k_entry
    out["k_stop_dist"] = k_stop * atr
    return out


def generate_signals(df, atr_period, k_entry, sma_period, k_stop):
    ind = indicators(df, atr_period, k_entry, sma_period, k_stop)

    close = df["close"].values
    atr = ind["atr"].values
    sma = ind["sma"].values
    r = ind["r_intradia"].values
    is_close_bar = ind["is_close_bar"].values.astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_bar_positions = np.where(is_close_bar)[0]

    in_position = False
    entry_price = np.nan
    exit_target_idx = -1

    for i in range(n):
        if in_position:
            # Stop: cierre por debajo de entry_price - k_stop * ATR actual
            if not np.isnan(atr[i]) and close[i] < (entry_price - k_stop * atr[i]):
                exits[i] = True
                in_position = False
            elif i == exit_target_idx:
                # Cierre del día siguiente en la barra de las 20:00 UTC
                exits[i] = True
                in_position = False

        if not in_position:
            if (
                is_close_bar[i]
                and not np.isnan(r[i])
                and not np.isnan(sma[i])
                and r[i] < -k_entry
                and close[i] > sma[i]
            ):
                entries[i] = True
                in_position = True
                entry_price = close[i]
                future_close_positions = close_bar_positions[close_bar_positions > i]
                if len(future_close_positions) > 0:
                    exit_target_idx = future_close_positions[0]
                else:
                    exit_target_idx = n - 1  # no queda otra barra de cierre: forzar salida al final de los datos

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits