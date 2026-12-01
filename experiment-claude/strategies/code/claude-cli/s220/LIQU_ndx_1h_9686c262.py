import numpy as np
import pandas as pd
import math

# ---------------------------------------------------------------------------
# Prima de iliquidez del cierre americano en NDX
#
# Tesis: en la última hora del contado se concentra ejecución forzada de flujo
# indexado (MOC, ETFs, rebalanceos). Si en esa franja horaria aparece una
# barra bajista con expansión de tics muy por encima de lo habitual para esa
# misma hora, el proveedor de liquidez está cobrando un descuento por
# absorber ese flujo forzado, descuento que tiende a revertir en la sesión
# siguiente. Se compra al cierre de esa barra "de liquidación" y se sale en la
# franja temprana de la sesión siguiente, con un stop basado en ATR por si la
# reversión no se produce.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "hora_cierre": (10, 23, "int"),   # hora (del índice) a partir de la cual se considera "cierre americano"
    "hora_salida": (0, 13, "int"),    # hora de la sesión siguiente a partir de la cual se sale por tiempo
    "vol_mult": (1.0, 3.0, "float"),  # múltiplo de la mediana de tics para considerar "expansión"
    "vol_lookback": (5, 30, "int"),   # nº de sesiones previas (misma hora) para la mediana de volumen
    "stop_atr": (0.5, 5.0, "float"),  # múltiplo de ATR(20) para el stop de protección
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _median_vol_same_hour(df, vol_lookback):
    """Mediana causal del volumen de tics en las mismas horas de las
    últimas `vol_lookback` sesiones (excluye la barra actual)."""
    hours = df.index.hour
    vol = df["volume"]
    median_vol = pd.Series(np.nan, index=df.index, dtype=float)
    for h in np.unique(hours):
        mask = hours == h
        sub = vol[mask]
        med = sub.rolling(window=vol_lookback, min_periods=vol_lookback).median().shift(1)
        median_vol.loc[sub.index] = med
    return median_vol


def indicators(df, hora_cierre, hora_salida, vol_mult, vol_lookback, stop_atr):
    hours = pd.Series(df.index.hour, index=df.index)

    # retorno propio de la barra (bajista si negativo)
    bar_return = (df["close"] - df["open"]) / df["open"]

    # expansión de tics respecto a la mediana histórica de esa misma hora
    median_vol = _median_vol_same_hour(df, vol_lookback)
    vol_ratio = df["volume"] / median_vol.replace(0, np.nan)

    # ATR(20) causal para el stop
    tr = _true_range(df)
    atr = tr.rolling(window=20, min_periods=20).mean()
    stop_threshold = -stop_atr * atr  # nivel de caída de precio (en puntos) que dispara el stop

    # condición cruda de entrada: barra de "cierre americano", bajista y con tics expandidos
    entry_cond = (
        (hours >= hora_cierre)
        & (bar_return < 0)
        & vol_ratio.notna()
        & (vol_ratio > vol_mult)
    )

    # flag informativo de la ventana horaria de salida por tiempo (sesión siguiente)
    exit_hour_flag = (hours >= hora_salida).astype(int)

    out = pd.DataFrame(
        {
            "hour": hours.astype(float),
            "bar_return": bar_return,
            "vol_ratio": vol_ratio,
            "atr": atr,
            "stop_threshold": stop_threshold,
            "entry_cond": entry_cond.astype(int),
            "exit_hour_flag": exit_hour_flag,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, hora_salida, vol_mult, vol_lookback, stop_atr):
    ind = indicators(df, hora_cierre, hora_salida, vol_mult, vol_lookback, stop_atr)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hours = df.index.hour
    session_date = df.index.normalize()
    close = df["close"].to_numpy(dtype=float)
    atr = ind["atr"].to_numpy(dtype=float)
    raw_entry = ind["entry_cond"].to_numpy(dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_date = None

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries.iat[i] = True
                in_position = True
                entry_price = close[i]
                entry_date = session_date[i]
        else:
            stop_hit = False
            if not math.isnan(atr[i]) and atr[i] > 0:
                if (close[i] - entry_price) <= -stop_atr * atr[i]:
                    stop_hit = True

            new_session = session_date[i] != entry_date
            time_exit = new_session and (hours[i] >= hora_salida)

            if stop_hit or time_exit:
                exits.iat[i] = True
                in_position = False
                entry_price = np.nan
                entry_date = None

    return entries, exits