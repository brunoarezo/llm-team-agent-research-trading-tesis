import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "umbral_d": (0.2, 3.0, "float"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, atr_n, umbral_d, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Barra de reapertura del contado de Tokio: primera barra 4h de cada
    # nuevo día calendario del feed. Es un hecho institucional (no se
    # calibra), y al depender solo del cambio de fecha del índice, dispara
    # de forma robusta sin asumir una hora concreta del dato de entrada.
    day = pd.Series(df.index.date, index=df.index)
    is_tokyo_open = day != day.shift(1)
    is_tokyo_open.iloc[0] = False

    # Con 6 barras de 4h por día (24h/4h), si la reapertura de hoy es la
    # barra P+6: el cierre de la sesión de contado de Tokio anterior
    # (~09:00-15:00 JST) es la barra P+1 -> shift(5) respecto a la barra
    # de reapertura; el último cierre antes de reabrir (fin del tramo
    # europeo/americano nocturno) es la barra P+5 -> shift(1). Ambas
    # referencias usan exclusivamente barras pasadas.
    close_prev_session = close.shift(5)
    close_overnight = close.shift(1)

    d_price = close_overnight - close_prev_session
    d_pct = d_price / close_prev_session
    # Umbral expresado en unidades de ATR pero en las MISMAS unidades de
    # precio que d_price (evita el desajuste de unidades % vs ATR
    # absoluto que impedía disparar la señal).
    umbral_price = umbral_d * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["is_tokyo_open"] = is_tokyo_open.astype(float)
    out["d_price"] = d_price
    out["d_pct"] = d_pct
    out["umbral_price"] = umbral_price
    return out


def generate_signals(df, atr_n, umbral_d, hold_bars):
    ind = indicators(df, atr_n, umbral_d, hold_bars)

    is_tokyo_open = ind["is_tokyo_open"] > 0.5
    valid = ind["atr"].notna() & ind["d_price"].notna()

    entries = (is_tokyo_open & valid & (ind["d_price"] > ind["umbral_price"])).fillna(False)
    exits = entries.shift(hold_bars).fillna(False)

    return entries.astype(bool), exits.astype(bool)