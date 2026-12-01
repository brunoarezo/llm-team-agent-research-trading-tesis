import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (12, 22, "int"),
    "n_debil": (2, 12, "int"),
    "n_tend": (50, 400, "int"),
    "salida_barras": (2, 30, "int"),
    "stop_atr": (0.5, 5.0, "float"),
}


def indicators(df, hora_cierre, n_debil, n_tend, salida_barras, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno acumulado de las últimas n_debil barras (mide debilidad reciente
    # hacia el cierre del viernes). Solo usa datos pasados/actuales.
    ret_debil = close.pct_change(n_debil)

    # Rango del día "hasta ahora" (acumulado, causal): al evaluarlo en la barra
    # de cierre del viernes coincide con el rango completo de esa sesión, sin
    # mirar datos futuros de la propia jornada.
    date_key = df.index.date
    day_high_cum = high.groupby(date_key).cummax()
    day_low_cum = low.groupby(date_key).cummin()
    day_range = (day_high_cum - day_low_cum).replace(0, np.nan)
    position_in_range = (close - day_low_cum) / day_range

    # Filtro de régimen: precio sobre media larga en barras de 1h.
    sma_tend = close.rolling(n_tend).mean()

    # ATR(14) para el stop.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    # Marca de la barra candidata a "cierre del viernes": viernes (dayofweek==4)
    # y hora declarada como parámetro (franja estrecha de cierre de sesión).
    is_friday = df.index.dayofweek == 4
    is_close_hour = df.index.hour == hora_cierre
    friday_close_flag = pd.Series(
        np.where(is_friday & is_close_hour, 1.0, 0.0), index=df.index
    )

    out = pd.DataFrame(
        {
            "ret_debil": ret_debil,
            "position_in_range": position_in_range,
            "sma_tend": sma_tend,
            "atr14": atr14,
            "friday_close_flag": friday_close_flag,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, n_debil, n_tend, salida_barras, stop_atr):
    ind = indicators(df, hora_cierre, n_debil, n_tend, salida_barras, stop_atr)
    close = df["close"]

    is_friday_close = ind["friday_close_flag"] == 1.0
    debil = ind["ret_debil"] < 0
    tercio_inferior = ind["position_in_range"] <= (1.0 / 3.0)
    regimen_alcista = close > ind["sma_tend"]

    entries = is_friday_close & debil & tercio_inferior & regimen_alcista
    entries = entries.fillna(False).astype(bool)

    # Precio de entrada vigente: se propaga desde la última entrada (causal).
    entry_price = close.where(entries).ffill()

    # Contador de barras desde la última entrada, sin usar información futura:
    # cada vez que hay una entrada se abre un nuevo "grupo" y se cuenta hacia
    # adelante dentro de ese grupo.
    entry_group = entries.cumsum()
    bars_since_entry = entries.groupby(entry_group).cumcount()

    hay_operacion_previa = entry_group > 0
    dentro_de_ventana = (bars_since_entry >= 1) & (bars_since_entry <= salida_barras)
    activo = hay_operacion_previa & dentro_de_ventana

    salida_por_tiempo = activo & (bars_since_entry == salida_barras)
    salida_por_stop = activo & (close < (entry_price - stop_atr * ind["atr14"]))

    exits = (salida_por_tiempo | salida_por_stop).fillna(False).astype(bool)

    return entries, exits