import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dias_objetivo": (1, 31, "int"),
    "ma_len": (10, 80, "int"),
    "hold_bars": (4, 16, "int"),
}

def _dias_desde_codigo(codigo):
    # codigo es un entero 1-31 interpretado como mascara de 5 bits
    # bit0=lunes(0) ... bit4=viernes(4). Se asegura al menos un dia.
    codigo = int(codigo)
    dias = [d for d in range(5) if (codigo >> d) & 1]
    if not dias:
        dias = [0]
    return dias

def indicators(df, dias_objetivo, ma_len, hold_bars):
    close = df["close"]
    ma = close.rolling(window=int(ma_len), min_periods=int(ma_len)).mean()
    dow = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["dow"] = dow
    out["close_above_ma"] = (close > ma.shift(1)).astype(float)
    return out

def generate_signals(df, dias_objetivo, ma_len, hold_bars):
    close = df["close"]
    ma_len = int(ma_len)
    hold_bars = int(hold_bars)

    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()
    ma_prev = ma.shift(1)  # filtro usa la MA de la barra previa ya cerrada
    close_above_ma = close > ma_prev

    dow = pd.Series(df.index.dayofweek, index=df.index)
    dias_validos = set(_dias_desde_codigo(dias_objetivo))
    es_dia_objetivo = dow.isin(dias_validos)

    fecha = pd.Series(df.index.date, index=df.index)
    es_primera_barra_dia = fecha.ne(fecha.shift(1))
    es_primera_barra_dia.iloc[0] = True

    entries = (es_dia_objetivo & es_primera_barra_dia & close_above_ma).fillna(False)

    entry_idx = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)
    n = len(df)
    exit_positions = entry_idx + hold_bars
    valid = exit_positions < n
    exits.iloc[exit_positions[valid]] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits