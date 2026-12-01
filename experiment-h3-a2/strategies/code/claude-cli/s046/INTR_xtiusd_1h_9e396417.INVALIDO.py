import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "drop_pct": (0.1, 1.5, "float"),        # caida nocturna minima (%) para considerar arrastre negativo
    "max_range_atr": (0.5, 3.0, "float"),   # rango nocturno maximo permitido, en multiplos de ATR(20)
    "hold_bars": (2, 12, "int"),            # barras en posicion tras la entrada
    "hora_apertura": (8, 18, "int"),        # hora (0-23) de reapertura de liquidez americana
    "hora_corte": (16, 23, "int"),          # hora (0-23) de cierre de la sesion previa
}


def _night_bars(hora_apertura, hora_corte):
    # numero de barras horarias entre el corte de la sesion previa y la reapertura
    n = (hora_apertura - hora_corte) % 24
    if n == 0:
        n = 24
    return n


def indicators(df, drop_pct, max_range_atr, hold_bars, hora_apertura, hora_corte):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    hours = df.index.hour

    # Cierre de la barra que marca el corte de la sesion previa, propagado hacia
    # adelante (ffill) solo con informacion ya conocida hasta cada barra.
    close_corte = close.where(hours == hora_corte).ffill()

    # Ultimo cierre conocido antes de la barra actual (informacion pasada).
    prev_close = close.shift(1)

    # Retorno nocturno: desde el cierre de corte hasta el ultimo cierre disponible
    # antes de la reapertura. Solo tiene sentido leerlo en la barra de apertura,
    # pero se calcula para toda la serie de forma causal.
    overnight_return_pct = (prev_close - close_corte) / close_corte * 100.0

    # Rango de la ventana nocturna (numero fijo de barras entre corte y apertura),
    # medido con las barras YA CERRADAS antes de la barra actual (shift(1)).
    n_bars = _night_bars(hora_apertura, hora_corte)
    night_high = high.rolling(n_bars).max().shift(1)
    night_low = low.rolling(n_bars).min().shift(1)
    night_range = night_high - night_low

    # ATR(20) causal: True Range con el cierre previo, media movil de 20 barras,
    # y se usa desplazado una barra para no incluir la barra de entrada.
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(20).mean()
    atr_prev = atr.shift(1)

    range_threshold = max_range_atr * atr_prev

    out = pd.DataFrame(index=df.index)
    out["close_corte"] = close_corte
    out["prev_close"] = prev_close
    out["overnight_return_pct"] = overnight_return_pct
    out["night_range"] = night_range
    out["atr_prev"] = atr_prev
    out["range_threshold"] = range_threshold
    out["drop_pct_param"] = float(drop_pct)
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, drop_pct, max_range_atr, hold_bars, hora_apertura, hora_corte):
    ind = indicators(df, drop_pct, max_range_atr, hold_bars, hora_apertura, hora_corte)

    is_open_hour = df.index.hour == hora_apertura

    cond_drop = ind["overnight_return_pct"] < -drop_pct
    cond_range = ind["night_range"] <= ind["range_threshold"]

    entries = is_open_hour & cond_drop & cond_range
    entries = entries.fillna(False).astype(bool)

    # Salida temprana: el precio recupera por completo el cierre de la sesion previa.
    exits_recover = df["close"] > ind["close_corte"]

    # Salida por tiempo: hold_bars barras despues de cada entrada.
    hold_bars_int = int(round(hold_bars))
    exits_timed = entries.shift(hold_bars_int, fill_value=False)

    exits = (exits_recover.fillna(False) | exits_timed).astype(bool)

    entries = entries.reindex(df.index, fill_value=False)
    exits = exits.reindex(df.index, fill_value=False)

    return entries, exits