import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Compra de la capitulacion por actividad extrema en XAGUSD 4h
#
# Tesis: una barra de 4h con volumen (proxy de tics) en el extremo superior
# de su distribucion reciente, que ademas cierra en el tercio inferior de su
# propio rango con retorno negativo, es la huella de una cascada de
# liquidacion forzada (margin calls / stop-outs), no de informacion nueva.
# Se compra al abrir la barra siguiente y se sale quando el precio recupera
# el punto medio del rango de esa barra de capitulacion (objetivo
# estructural), por tiempo maximo en posicion, o por stop bajo el low de la
# barra de capitulacion.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "lookback": (20, 120, "int"),      # ventana para el percentil de volumen
    "vol_pct": (0.70, 0.98, "float"),  # percentil minimo de volumen exigido
    "close_pos": (0.15, 0.45, "float"),# umbral de cierre en tercio inferior
    "hold_max": (3, 40, "int"),        # barras maximas en posicion
    "stop_frac": (0.1, 2.0, "float"),  # stop = low_cap - stop_frac * rango_cap
}


def indicators(df, lookback, vol_pct, close_pos, hold_max, stop_frac):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    bar_range = high - low
    safe_range = bar_range.replace(0.0, np.nan)

    # posicion del cierre dentro del rango de la propia barra: (close-low)/rango
    close_position = (close - low) / safe_range
    close_position = close_position.fillna(0.5)

    # retorno intrabarra (signo de la barra)
    bar_return = (close - open_) / open_

    # percentil causal del volumen de la barra actual dentro de las ultimas
    # `lookback` barras (incluida ella misma): solo mira hacia atras.
    def _pct_rank(x):
        return (x <= x[-1]).mean()

    vol_percentile = volume.rolling(window=lookback, min_periods=lookback).apply(
        _pct_rank, raw=True
    )

    # punto medio del rango de cada barra (referencia estructural de salida)
    bar_mid = (high + low) / 2.0

    capitulation_signal = (
        (vol_percentile > vol_pct)
        & (close_position < close_pos)
        & (bar_return < 0)
    ).astype(float)

    out = pd.DataFrame(
        {
            "vol_percentile": vol_percentile,
            "close_position": close_position,
            "bar_return": bar_return,
            "bar_range": bar_range,
            "bar_mid": bar_mid,
            "capitulation_signal": capitulation_signal,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback, vol_pct, close_pos, hold_max, stop_frac):
    ind = indicators(df, lookback, vol_pct, close_pos, hold_max, stop_frac)

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    bar_mid = ind["bar_mid"].to_numpy()
    cap_signal = ind["capitulation_signal"].fillna(0.0).to_numpy().astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    cap_low = cap_high = cap_mid_ref = np.nan
    bars_since_entry = 0

    for i in range(n):
        if not in_pos:
            # la condicion se evaluo sobre la barra i-1 ya cerrada;
            # se entra en la apertura de la barra i (la siguiente)
            if i > 0 and cap_signal[i - 1]:
                entries[i] = True
                in_pos = True
                cap_low = low[i - 1]
                cap_high = high[i - 1]
                cap_mid_ref = bar_mid[i - 1]
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            cap_range = cap_high - cap_low
            stop_level = cap_low - stop_frac * cap_range

            cond_recover = close[i] > cap_mid_ref
            cond_stop = close[i] < stop_level
            cond_time = bars_since_entry >= hold_max

            if cond_recover or cond_stop or cond_time:
                exits[i] = True
                in_pos = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s