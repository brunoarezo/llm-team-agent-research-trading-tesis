import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 4, "int"),
    "umbral_sesion_debil": (-0.008, 0.0, "float"),
    "filtro_atr_min": (0.0, 1.5, "float"),
    "hold_bars": (3, 12, "int"),
}


def _session_return(df):
    # Retorno de "sesion americana" aproximado como el retorno de cierre a
    # cierre entre la barra de las 21:00 (cierre aprox. de NY) del dia
    # anterior y la barra de las 13:00 (apertura aprox. de NY) del mismo dia
    # anterior, usando solo barras ya cerradas. Para no depender de un
    # calendario de sesiones exacto, se aproxima con el retorno acumulado de
    # las ultimas 8 barras horarias (~ sesion americana completa) evaluado en
    # cada cierre de barra, y luego se usa el valor correspondiente al cierre
    # de la ultima barra antes de las 21:00 del dia anterior a traves de un
    # shift fijo. Todo esto se calcula exclusivamente con shift positivo
    # (pasado), nunca con datos futuros.
    close = df["close"]
    # retorno sobre 8 barras horarias cerradas (ventana tipica de sesion
    # americana en timeframe 1h), evaluado y disponible ya en la barra
    # de cierre t.
    sess_ret = close.pct_change(8)
    return sess_ret


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, hora_entrada, umbral_sesion_debil, filtro_atr_min, hold_bars):
    close = df["close"]

    # Retorno de la sesion americana previa, medido de cierre a cierre sobre
    # barras cerradas (8 barras horarias ~ sesion americana), luego
    # desplazado una barra para asegurar que solo se usa informacion ya
    # materializada (la sesion debe estar completamente cerrada antes de
    # evaluar la condicion en la barra actual).
    sess_ret = _session_return(df).shift(1)

    # Rango verdadero medio de las ultimas 24 barras cerradas (excluyendo la
    # barra actual), y su propia media de 120 barras para normalizar.
    tr = _true_range(df)
    atr24 = tr.rolling(24).mean().shift(1)
    atr24_avg120 = atr24.rolling(120).mean()
    atr_ratio = atr24 / atr24_avg120

    hour = df.index.hour
    hour_series = pd.Series(hour, index=df.index)
    is_entry_hour = (hour_series == hora_entrada).astype(float)

    out = pd.DataFrame(index=df.index)
    out["sess_ret_prev"] = sess_ret
    out["atr24"] = atr24
    out["atr24_avg120"] = atr24_avg120
    out["atr_ratio"] = atr_ratio
    out["is_entry_hour"] = is_entry_hour
    out["close"] = close
    return out


def generate_signals(df, hora_entrada, umbral_sesion_debil, filtro_atr_min, hold_bars):
    ind = indicators(df, hora_entrada, umbral_sesion_debil, filtro_atr_min, hold_bars)

    hour = pd.Series(df.index.hour, index=df.index)

    weak_session = ind["sess_ret_prev"] < umbral_sesion_debil
    vol_filter = ind["atr_ratio"] > filtro_atr_min
    entry_hour = hour == hora_entrada

    valid = ind["sess_ret_prev"].notna() & ind["atr_ratio"].notna()

    entries = (entry_hour & weak_session & vol_filter & valid).fillna(False)

    entry_idx = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)
    n = len(df)
    exit_positions = entry_idx + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits