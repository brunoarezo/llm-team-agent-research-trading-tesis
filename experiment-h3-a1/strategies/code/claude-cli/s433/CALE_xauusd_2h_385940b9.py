import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Prima del fin de semana en el oro: cobrar por cargar el riesgo de hueco
# que nadie quiere el viernes.
#
# Entrada: se construye una bandera "is_candidate" calculada SOLO a partir
# de la marca de tiempo propia de cada barra (su índice) más un desplazamiento
# fijo de calendario (constante de 2h por barra, conocida de antemano porque
# el timeframe es fijo). No se consulta ningún valor futuro de precio ni de
# ninguna otra fila: dado el timestamp de la barra actual, sabemos de
# antemano si, sumándole 2h*(entry_offset_bars+1), caemos en fin de semana.
# Eso identifica, sin mirar al futuro, la barra "offset" anterior al cierre
# semanal (la última barra del viernes es el caso offset=0).
#
# Salida: se detecta la barra de reapertura semanal ("is_first_of_week")
# comparando el día de la semana de la barra actual con el de la barra
# INMEDIATAMENTE ANTERIOR (shift(1), estrictamente hacia atrás, permitido).
# Si la barra actual es lunes y la anterior fue viernes/sábado/domingo, es la
# barra de reapertura. La salida ocurre hold_bars barras después de esa
# reapertura, usando shift(hold_bars) con desplazamiento POSITIVO (hacia
# atrás en el tiempo, nunca shift(-n)): en la barra actual simplemente
# preguntamos "¿la reapertura ocurrió hace hold_bars barras?", lo cual es
# información ya disponible en el momento presente.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "vol_lookback": (5, 80, "int"),
    "vol_pct": (30.0, 100.0, "float"),
    "hold_bars": (1, 10, "int"),
    "entry_offset_bars": (0, 5, "int"),
}


def indicators(df, vol_lookback, vol_pct, hold_bars, entry_offset_bars):
    close = df["close"]

    # --- volatilidad realizada (solo pasado) ---
    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_lookback).std()

    # percentil causal: rank() de rolling() ordena la última observación de
    # la ventana (la actual) respecto a las anteriores dentro de esa misma
    # ventana, sin usar ningún dato posterior.
    min_per = min(250, max(vol_lookback * 2, 10))
    vol_rank_pct = realized_vol.rolling(250, min_periods=min_per).rank(pct=True) * 100.0

    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)

    # Barra "candidata" de entrada: aquella cuyo timestamp, al sumarle un
    # desplazamiento fijo de calendario (2h por el número de barras de
    # offset), cae ya en fin de semana. Esto se calcula únicamente con el
    # timestamp propio de la barra actual (información siempre conocida de
    # antemano), nunca leyendo filas futuras del dataframe.
    step_hours = 2 * (entry_offset_bars + 1)
    next_slot = idx + pd.Timedelta(hours=step_hours)
    next_dow = pd.Series(next_slot.dayofweek, index=idx)
    is_candidate = ((dow == 4) & (next_dow >= 5)).astype(float)

    # Barra de reapertura semanal: comparamos el día de semana actual con el
    # de la barra inmediatamente ANTERIOR (shift(1), pasado, permitido).
    prev_dow = dow.shift(1)
    is_first_of_week = ((dow == 0) & (prev_dow.isin([4, 5, 6]))).astype(float)

    out = pd.DataFrame(
        {
            "realized_vol": realized_vol,
            "vol_rank_pct": vol_rank_pct,
            "is_candidate": is_candidate,
            "is_first_of_week": is_first_of_week,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_lookback, vol_pct, hold_bars, entry_offset_bars):
    ind = indicators(df, vol_lookback, vol_pct, hold_bars, entry_offset_bars)

    low_vol = ind["vol_rank_pct"] <= vol_pct
    entries = (ind["is_candidate"] > 0.5) & low_vol.fillna(False)
    entries = entries.fillna(False)

    # shift(hold_bars) con desplazamiento positivo: mira hold_bars barras
    # hacia atrás (pasado), nunca hacia adelante.
    reopened_hold_bars_ago = ind["is_first_of_week"].shift(hold_bars) > 0.5
    exits = reopened_hold_bars_ago.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits