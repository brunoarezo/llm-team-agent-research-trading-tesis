import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),      # 0=lunes ... 4=viernes: día de la semana en el que se abre la entrada
    "umbral_ret": (0.0, 3.0, "float"), # umbral en unidades de ATR para el retorno negativo del día anterior
    "atr_n": (5, 30, "int"),           # periodo del ATR usado para normalizar el retorno diario
    "hold_bars": (1, 12, "int"),       # barras de 4h que se mantiene la posición tras la entrada
}


def _contexto_diario(df, atr_n):
    """
    Construye, sin usar información futura, las series intermedias necesarias:
    - atr: ATR causal calculado sobre barras de 4h.
    - date_s: fecha calendario (normalizada) de cada barra.
    - weekday: día de la semana (0=lunes ... 6=domingo) de cada barra.
    - is_day_start: True en la primera barra de cada día calendario.
    - prev_day_ret_norm: retorno del día calendario ANTERIOR (ya cerrado por completo),
      normalizado por el ATR vigente al cierre de ese día anterior, asignado a
      todas las barras del día siguiente. No usa ninguna barra del día actual.
    - week_id: identificador de semana ISO (año*100+semana) para no cruzar fin de semana.
    - pos_s: posición entera de cada barra dentro del DataFrame.
    """
    idx = df.index

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    date_s = pd.Series(idx.normalize(), index=idx)
    weekday = pd.Series(idx.dayofweek, index=idx)
    is_day_start = date_s.ne(date_s.shift(1))

    # Agregados por día calendario (open del primer 4h, close del último 4h, ATR del último 4h)
    daily_open = df.groupby(date_s)["open"].transform("first").groupby(date_s).first()
    daily_close = df.groupby(date_s)["close"].transform("last").groupby(date_s).first()
    daily_atr_end = atr.groupby(date_s).last()

    daily_ret_price = daily_close - daily_open
    daily_ret_norm = daily_ret_price / daily_atr_end.replace(0.0, np.nan)

    # El retorno del día D solo puede usarse a partir del día D+1: se desplaza un día completo.
    prev_day_ret_norm_daily = daily_ret_norm.shift(1)
    prev_day_ret_norm = date_s.map(prev_day_ret_norm_daily)

    iso = idx.isocalendar()
    week_id = pd.Series(iso["year"].values * 100 + iso["week"].values, index=idx)

    pos_s = pd.Series(np.arange(len(df)), index=idx)

    return atr, date_s, weekday, is_day_start, prev_day_ret_norm, week_id, pos_s


def indicators(df, dia_entrada, umbral_ret, atr_n, hold_bars):
    atr, date_s, weekday, is_day_start, prev_day_ret_norm, week_id, pos_s = _contexto_diario(
        df, atr_n
    )

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["weekday"] = weekday.astype(float)
    out["is_day_start"] = is_day_start.astype(float)
    out["prev_day_ret_norm"] = prev_day_ret_norm
    return out


def generate_signals(df, dia_entrada, umbral_ret, atr_n, hold_bars):
    atr, date_s, weekday, is_day_start, prev_day_ret_norm, week_id, pos_s = _contexto_diario(
        df, atr_n
    )

    # Entrada: primera barra de 4h del día de la semana objetivo, cuando el retorno
    # del día calendario anterior (ya cerrado) fue negativo y por debajo de -umbral_ret
    # en unidades de ATR. NaN (falta de historia previa o ATR sin madurar) evalúa a False.
    entries = is_day_start & (weekday == dia_entrada) & (prev_day_ret_norm < -umbral_ret)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = pos_s[entries.values].values
    if len(entry_positions) > 0:
        last_pos_of_week = pos_s.groupby(week_id).transform("max").values
        target_positions = np.minimum(
            entry_positions + hold_bars, last_pos_of_week[entry_positions]
        )
        target_positions = np.clip(target_positions, 0, n - 1)
        exits.iloc[target_positions] = True

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits