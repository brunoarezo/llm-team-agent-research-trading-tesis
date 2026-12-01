import pandas as pd
import numpy as np

PARAM_SPACE = {
    "j": (1, 6, "int"),
    "m": (6, 36, "int"),
}

# Constantes fijas del contrato (no son parámetros libres):
#   - 0.4 ATR60: colchón de ruptura sobre el techo de contado
#   - 0.5 ATR60: colchón de fallo bajo el nivel conquistado
#   - horas de contado abierto para formar el nivel: {16,18,20,22}
#   - horas habilitadas para ENTRAR: {16,18,20} (se excluye 22, que cubre
#     NY 15:00-17:00 y entraría tras la campana de cierre)
#   - ATR60: ventana fija de 60 barras, rezagada una barra
_CONTADO_HOURS = (16, 18, 20, 22)
_ENTRY_HOURS = (16, 18, 20)
_BREAK_MULT = 0.4
_FAIL_MULT = 0.5
_ATR_WINDOW = 60


def _true_range(df):
    prev_close = df["close"].shift(1)
    r1 = df["high"] - df["low"]
    r2 = (df["high"] - prev_close).abs()
    r3 = (df["low"] - prev_close).abs()
    return pd.concat([r1, r2, r3], axis=1).max(axis=1)


def _techo_frozen(df, j):
    """Techo_j congelado por jornada de broker: máximo de los high de las
    barras con hora de broker en {16,18,20,22} de las j jornadas YA
    CERRADAS, fijo durante toda la jornada en curso."""
    hour = df.index.hour
    is_contado = pd.Series(hour, index=df.index).isin(_CONTADO_HOURS)
    contado_high = df["high"].where(is_contado)

    day_key = df.index.floor("D")
    day_key_series = pd.Series(day_key, index=df.index)

    day_max = contado_high.groupby(day_key).max()
    # techo vigente al abrir cada jornada: máximo de las j jornadas previas
    # ya cerradas (se excluye la jornada en curso con shift(1))
    techo_por_dia = day_max.shift(1).rolling(window=j, min_periods=j).max()

    techo_frozen = day_key_series.map(techo_por_dia)
    techo_frozen.index = df.index
    return techo_frozen


def indicators(df, j, m):
    hour = pd.Series(df.index.hour, index=df.index)

    tr = _true_range(df)
    atr60 = tr.rolling(window=_ATR_WINDOW, min_periods=_ATR_WINDOW).mean().shift(1)

    techo_j = _techo_frozen(df, j)

    upper = techo_j + _BREAK_MULT * atr60
    lower_ref = techo_j - _FAIL_MULT * atr60

    cond2 = (df["close"] > upper).astype(float)
    # dormancia: ninguna de las m barras ANTERIORES cumplió (2)
    no_recent_break = (cond2.shift(1).rolling(window=m, min_periods=m).max() == 0).astype(float)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour.astype(float)
    out["atr60"] = atr60
    out["techo_j"] = techo_j
    out["upper_break_level"] = upper
    out["lower_fail_ref"] = lower_ref
    out["cond_ruptura"] = cond2
    out["dormancia_ok"] = no_recent_break
    return out


def generate_signals(df, j, m):
    ind = indicators(df, j, m)

    hour = ind["hour"].values
    atr60 = ind["atr60"].values
    techo_j = ind["techo_j"].values
    cond2 = ind["cond_ruptura"].values.astype(bool)
    dormancia_ok = ind["dormancia_ok"].values.astype(bool)

    valid_techo = ~np.isnan(techo_j)
    valid_atr = ~np.isnan(atr60)

    entry_hour_ok = np.isin(hour, _ENTRY_HOURS)

    raw_entry = entry_hour_ok & cond2 & dormancia_ok & valid_techo & valid_atr

    n = len(df)
    close = df["close"].values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    pending_exit = False
    nivel_e = np.nan
    max_hold = 0
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1

            if not pending_exit:
                cond_a = (not np.isnan(nivel_e)) and (not np.isnan(atr60[i])) and \
                    (close[i] < nivel_e - _FAIL_MULT * atr60[i])
                cond_b = bars_since_entry >= max_hold
                triggered = cond_a or cond_b
            else:
                triggered = True

            if triggered:
                if hour[i] != 0:
                    exits[i] = True
                    in_position = False
                    pending_exit = False
                    nivel_e = np.nan
                    bars_since_entry = 0
                    max_hold = 0
                else:
                    pending_exit = True
        else:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                pending_exit = False
                nivel_e = techo_j[i]
                bars_since_entry = 0
                max_hold = max(10, min(24, 6 * j))

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits