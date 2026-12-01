import pandas as pd
import numpy as np

# Hora fija (en el huso horario del índice del dataframe) en la que se
# considera cerrada la sesión americana. No es un parámetro libre: es una
# convención de calendario, no algo que deba optimizarse.
HORA_FIN_SESION_NY = 21

PARAM_SPACE = {
    "hora_ini": (5, 10, "int"),     # apertura de Londres (hora del índice)
    "hora_fin": (11, 16, "int"),    # fin del tramo de Londres / arranque del solapamiento con NY
    "k": (0.1, 2.0, "float"),       # múltiplo del ATR de sesión exigido al retorno de Londres
    "atr_n": (5, 30, "int"),        # periodo del ATR usado como referencia de rango
    "hold_bars": (2, 12, "int"),    # barras máximas de permanencia tras la entrada
}


def _atr_causal(df, atr_n):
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


def indicators(df, hora_ini, hora_fin, k, atr_n, hold_bars):
    hour = pd.Series(df.index.hour, index=df.index)
    date = pd.Series(df.index.date, index=df.index)

    atr = _atr_causal(df, atr_n)

    base = pd.DataFrame(
        {"date": date.values, "hour": hour.values, "close": df["close"].values, "atr": atr.values},
        index=df.index,
    )

    filas_ini = base.loc[base["hour"] == hora_ini]
    filas_fin = base.loc[base["hour"] == hora_fin]

    close_ini_por_dia = filas_ini.groupby("date")["close"].first()
    close_fin_por_dia = filas_fin.groupby("date")["close"].first()
    atr_fin_por_dia = filas_fin.groupby("date")["atr"].first()

    close_ini_map = date.map(close_ini_por_dia)
    close_fin_map = date.map(close_fin_por_dia)
    atr_fin_map = date.map(atr_fin_por_dia)

    # El retorno de Londres y el ATR de referencia solo "existen" para el
    # modelo a partir de que la barra de hora_fin ya cerró ese mismo día;
    # antes de eso, aunque el groupby los calcule para el día, se anulan
    # para no adelantar información dentro de la jornada.
    disponible = hour >= hora_fin
    retorno_londres = close_fin_map.where(disponible) - close_ini_map.where(disponible)
    atr_sesion = atr_fin_map.where(disponible)
    umbral = k * atr_sesion

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["close_ini_londres"] = close_ini_map.where(disponible)
    out["close_fin_londres"] = close_fin_map.where(disponible)
    out["retorno_londres"] = retorno_londres
    out["atr_sesion"] = atr_sesion
    out["umbral"] = umbral
    return out


def generate_signals(df, hora_ini, hora_fin, k, atr_n, hold_bars):
    ind = indicators(df, hora_ini, hora_fin, k, atr_n, hold_bars)
    hour = pd.Series(df.index.hour, index=df.index)
    date = pd.Series(df.index.date, index=df.index)
    n = len(df)
    pos = pd.Series(np.arange(n), index=df.index)

    condicion = (ind["retorno_londres"] > 0) & (ind["retorno_londres"] > ind["umbral"])
    condicion_en_fin = condicion & (hour == hora_fin)

    # Se evalúa una sola vez al día, sobre la barra de hora_fin ya cerrada;
    # la entrada ocurre en la apertura de la barra siguiente.
    entradas = condicion_en_fin.shift(1, fill_value=False).astype(bool)

    # Posición de la barra de cierre de la sesión americana, por día.
    base = pd.DataFrame({"date": date.values, "hour": hour.values, "pos": pos.values}, index=df.index)
    filas_ny = base.loc[base["hour"] == HORA_FIN_SESION_NY]
    pos_cierre_ny_por_dia = filas_ny.groupby("date")["pos"].first()
    pos_cierre_ny_map = date.map(pos_cierre_ny_por_dia)

    entry_pos = pos.where(entradas)
    objetivo_hold = entry_pos + hold_bars
    objetivo_sesion = pos_cierre_ny_map.where(entradas)

    exit_pos = pd.concat([objetivo_hold, objetivo_sesion], axis=1).min(axis=1, skipna=True)
    exit_pos = exit_pos.clip(upper=n - 1)

    salidas = pd.Series(False, index=df.index)
    objetivos_validos = exit_pos.dropna().astype(int)
    if len(objetivos_validos) > 0:
        salidas.iloc[objetivos_validos.values] = True

    return entradas, salidas