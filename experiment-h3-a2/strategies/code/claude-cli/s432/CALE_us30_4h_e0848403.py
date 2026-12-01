import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# US30 4h: prima del tramo nocturno cobrada por día de la semana,
# comprada tras cierre de sesión débil
# ---------------------------------------------------------------------------
# Se asume que las barras de 4h están alineadas a horas fijas (p.ej. UTC
# 00/04/08/12/16/20). La barra cuyo cierre cae a las 20:00 se usa como proxy
# del cierre de la sesión de contado estadounidense (último tramo de 4h antes
# del hueco nocturno); la barra siguiente (hora 00:00 del día siguiente) es la
# apertura del siguiente tramo nocturno. Esto se determina únicamente con el
# timestamp de la propia barra (hora del día), sin mirar barras futuras.

PARAM_SPACE = {
    "umbral_cierre_debil": (-1.0, 1.0, "float"),
    "atr_len": (10, 80, "int"),
    "dias_activos": (1, 12345, "int"),
    "hold_bars": (1, 5, "int"),
}

_CLOSE_SESSION_HOUR = 20  # hora (UTC) de la barra de 4h que cubre el cierre de contado


def _decode_dias_activos(dias_activos):
    """Convierte el entero (p.ej. 12345) en el conjunto de días hábiles activos.
    Cada dígito decimal representa un día ISO (1=lunes ... 5=viernes). Dígitos
    fuera de ese rango se ignoran."""
    digits = [int(ch) for ch in str(int(dias_activos))]
    return {d for d in digits if 1 <= d <= 5}


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    return atr


def indicators(df, umbral_cierre_debil, atr_len, dias_activos, hold_bars):
    atr = _atr(df, atr_len)

    day_key = df.index.normalize()
    day_open = df.groupby(day_key)["open"].transform("first")

    session_return_abs = df["close"] - day_open
    session_return_atr = session_return_abs / atr.replace(0, np.nan)

    hour = pd.Series(df.index.hour, index=df.index)
    is_close_bar = (hour == _CLOSE_SESSION_HOUR)

    weekday_iso = pd.Series(df.index.dayofweek + 1, index=df.index)  # 1=lunes..7=domingo
    dias_set = _decode_dias_activos(dias_activos)
    dia_activo = weekday_iso.isin(dias_set) if len(dias_set) > 0 else pd.Series(False, index=df.index)

    out = pd.DataFrame(
        {
            "atr": atr,
            "day_open": day_open,
            "session_return_atr": session_return_atr,
            "is_close_bar": is_close_bar.astype(float),
            "weekday_iso": weekday_iso.astype(float),
            "dia_activo": dia_activo.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_cierre_debil, atr_len, dias_activos, hold_bars):
    ind = indicators(df, umbral_cierre_debil, atr_len, dias_activos, hold_bars)

    valid = ind["atr"].notna() & ind["session_return_atr"].notna()
    cierre_debil = ind["session_return_atr"] < umbral_cierre_debil
    is_close_bar = ind["is_close_bar"] > 0.5
    dia_activo = ind["dia_activo"] > 0.5

    entries = (is_close_bar & cierre_debil & dia_activo & valid).fillna(False)

    exits = entries.shift(hold_bars, fill_value=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits