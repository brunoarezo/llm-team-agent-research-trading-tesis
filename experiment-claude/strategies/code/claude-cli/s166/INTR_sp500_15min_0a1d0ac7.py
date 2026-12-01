import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Estrategia: "Barrido de maximos con rechazo inmediato" (SP500, 15min)
#
# Tesis: los stops de cortos / ordenes de ruptura se acumulan justo encima del
# maximo reciente (HH). Cuando el precio los barre (high > HH) pero la barra
# cierra de nuevo dentro del rango (close < HH) y en la parte baja de su
# propio rango, el barrido fue flujo forzado (stops) absorbido por un market
# maker que ahora debe descargar inventario: el nivel vuelve a actuar como
# soporte. Se confirma con volumen por encima de la media reciente (el
# barrido realmente movio flujo). Entrada en la apertura de la barra
# siguiente. Salida por reversion al maximo (objetivo), por invalidacion
# (stop bajo el low de la barra de rechazo) o por tiempo maximo en el trade.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "lookback": (10, 60, "int"),      # barras cerradas para calcular el HH previo
    "rej_ratio": (0.15, 0.50, "float"),  # umbral de cierre en el tercio inferior del rango
    "vol_mult": (0.8, 2.0, "float"),  # multiplicador sobre la media de volumen de 20 barras
    "stop_atr": (0.5, 3.0, "float"),  # distancia del stop en múltiplos de ATR(14)
    "hold_bars": (5, 40, "int"),      # barras máximas en el trade
}


def indicators(df, lookback, rej_ratio, vol_mult, stop_atr, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # HH: máximo de las 'lookback' barras cerradas ANTERIORES a la barra actual
    hh = high.shift(1).rolling(lookback, min_periods=lookback).max()

    # posición del cierre dentro del rango propio de la barra
    bar_range = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / bar_range

    # volumen medio de las 20 barras cerradas anteriores (excluye la actual)
    vol_avg = volume.shift(1).rolling(20, min_periods=20).mean()

    # ATR(14) clásico, con TR calculado sobre el cierre previo (sin futuro)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    swept = (high > hh).astype(float)
    rejected = ((close < hh) & (close_pos < rej_ratio)).astype(float)
    vol_confirm = (volume > vol_avg * vol_mult).astype(float)

    signal_bar = (
        (high > hh)
        & (close < hh)
        & (close_pos < rej_ratio)
        & (volume > vol_avg * vol_mult)
    ).fillna(False).astype(float)

    out = pd.DataFrame(
        {
            "hh": hh,
            "close_pos": close_pos,
            "vol_avg": vol_avg,
            "atr": atr,
            "swept": swept,
            "rejected": rejected,
            "vol_confirm": vol_confirm,
            "signal_bar": signal_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback, rej_ratio, vol_mult, stop_atr, hold_bars):
    ind = indicators(df, lookback, rej_ratio, vol_mult, stop_atr, hold_bars)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    signal_bar = ind["signal_bar"].fillna(0.0).to_numpy()
    hh = ind["hh"].to_numpy()
    atr = ind["atr"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()

    in_position = False
    target = np.nan
    stop_level = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_target = close[i] > target
            hit_stop = close[i] < stop_level
            hit_time = bars_held >= hold_bars
            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
            continue

        # solo evaluamos entrada usando la señal de la barra k = i-1, ya cerrada
        if i >= 1:
            k = i - 1
            if signal_bar[k] > 0.5 and not np.isnan(hh[k]) and not np.isnan(atr[k]):
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
                target = hh[k]
                stop_level = low[k] - stop_atr * atr[k]

    return entries, exits