import pandas as pd

# Constantes de calendario de la sesión (no son parámetros libres: son la
# geometría horaria de la subasta de Xetra, no algo que deba optimizarse).
HORA_APERTURA = 7        # UTC, primera barra de la sesión europea (subasta apertura)
HORA_CONTEXTO_INI = 13   # UTC del día anterior, inicio de la ventana "cierre americano"
HORA_CIERRE_EUROPA = 15  # UTC, salida por tiempo antes de la apertura americana

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "ctx_umbral": (0.0, 3.0, "float"),
    "gap_k": (0.1, 3.0, "float"),
    "stop_k": (0.5, 5.0, "float"),
    "n_slow": (10, 150, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def _hours_back(hora_destino, hora_origen):
    # nº de barras de 1h hacia atrás desde hora_origen hasta la última
    # ocurrencia de hora_destino (normalmente el día anterior).
    diff = (hora_origen - hora_destino) % 24
    if diff == 0:
        diff = 24
    return diff


def indicators(df, atr_n, ctx_umbral, gap_k, stop_k, n_slow):
    close = df["close"]
    open_ = df["open"]
    idx_hour = df.index.hour
    session_date = df.index.normalize()

    atr = _atr(df, atr_n)
    slow_ma = close.rolling(n_slow, min_periods=n_slow).mean()

    is_open_bar = pd.Series(idx_hour == HORA_APERTURA, index=df.index)

    # cierre de la barra inmediatamente anterior = cierre de la sesión previa
    # cuando nos situamos en la barra de apertura del día
    prev_close = close.shift(1)

    hours_back = _hours_back(HORA_CONTEXTO_INI, HORA_APERTURA)
    context_start_price = close.shift(hours_back)

    gap_ret = (close - open_).where(is_open_bar)          # retorno de la propia barra de apertura
    context_ret = (prev_close - context_start_price).where(is_open_bar)  # tramo americano previo

    prev_session_close = prev_close.where(is_open_bar).groupby(session_date).ffill()
    entry_price = close.where(is_open_bar).groupby(session_date).ffill()
    atr_entry = atr.where(is_open_bar).groupby(session_date).ffill()

    stop_level = entry_price - stop_k * atr_entry

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["slow_ma"] = slow_ma
    out["gap_ret"] = gap_ret
    out["context_ret"] = context_ret
    out["prev_session_close"] = prev_session_close
    out["entry_price"] = entry_price
    out["stop_level"] = stop_level
    out["is_open_bar"] = is_open_bar.astype(float)
    return out


def generate_signals(df, atr_n, ctx_umbral, gap_k, stop_k, n_slow):
    ind = indicators(df, atr_n, ctx_umbral, gap_k, stop_k, n_slow)
    close = df["close"]
    idx_hour = df.index.hour

    is_open_bar = ind["is_open_bar"] == 1.0
    in_session = pd.Series(
        (idx_hour > HORA_APERTURA) & (idx_hour <= HORA_CIERRE_EUROPA), index=df.index
    )

    # contexto: cierre americano previo no muy negativo (ideal, positivo),
    # medido en las mismas unidades de precio que el ATR
    context_ok = ind["context_ret"] >= -ctx_umbral * ind["atr"]
    # desfase: la propia barra de apertura cede muy por encima de su volatilidad habitual
    gap_ok = ind["gap_ret"] < -gap_k * ind["atr"]
    # régimen: no comprar debilidad de apertura dentro de una tendencia bajista estructural
    regime_ok = close > ind["slow_ma"]

    entries = (is_open_bar & context_ok & gap_ok & regime_ok).fillna(False).astype(bool)

    time_exit = pd.Series(idx_hour == HORA_CIERRE_EUROPA, index=df.index)
    tp_hit = close > ind["prev_session_close"]      # se cierra el desfase con el cierre previo
    sl_hit = close < ind["stop_level"]               # stop en unidades de ATR desde la entrada

    exits = (in_session & (time_exit | tp_hit | sl_hit)).fillna(False).astype(bool)

    return entries, exits