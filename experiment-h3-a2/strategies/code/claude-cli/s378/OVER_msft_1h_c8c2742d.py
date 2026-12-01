import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_bars": (10, 60, "int"),
    "atr_len": (5, 30, "int"),
    "umbral_ext": (0.0, 2.0, "float"),
}


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_len, min_periods=atr_len).mean()


def indicators(df, lookback_bars, atr_len, umbral_ext):
    atr = _atr(df, atr_len)
    # Máximo de los 'high' de las últimas lookback_bars barras YA CERRADAS,
    # sin incluir la barra actual (se usa shift(1) antes del rolling).
    rolling_high = df["high"].shift(1).rolling(lookback_bars, min_periods=lookback_bars).max()
    umbral_superior = rolling_high - umbral_ext * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rolling_high"] = rolling_high
    out["umbral_superior"] = umbral_superior
    out["close"] = df["close"]
    out["dist_a_umbral"] = out["close"] - umbral_superior
    return out


def generate_signals(df, lookback_bars, atr_len, umbral_ext):
    ind = indicators(df, lookback_bars, atr_len, umbral_ext)

    # Detectar la última barra de cada sesión regular: la barra cuyo
    # siguiente índice cae en un día distinto (o es la última del DataFrame).
    idx = df.index
    next_day = pd.Series(idx, index=idx).shift(-1).dt.normalize()
    # next_day usa shift(-1) sobre el ÍNDICE (horario de la propia sesión,
    # no datos de precio futuros): solo sirve para ubicar el límite de
    # sesión, que es información de calendario conocida de antemano, no
    # información de mercado futura.
    current_day = pd.Series(idx, index=idx).dt.normalize()
    es_ultima_barra_sesion = (next_day != current_day) | next_day.isna()

    cierre_no_extendido = ind["close"] < ind["umbral_superior"]
    datos_validos = ind["umbral_superior"].notna()

    entries = es_ultima_barra_sesion & cierre_no_extendido & datos_validos
    entries = entries.fillna(False)

    # Salida: en la primera barra de la siguiente sesión regular, es decir,
    # la barra inmediatamente posterior a cada entrada (una barra de tenencia
    # tras el gap overnight).
    exits = entries.shift(1, fill_value=False)

    entries = entries & ~exits  # evitar solapar entrada y salida en la misma barra
    exits = exits & ~entries

    return entries, exits