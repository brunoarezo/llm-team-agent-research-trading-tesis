import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_corte": (14, 16, "int"),
    "umbral_ret": (0.5, 3.0, "float"),
    "n_sesiones": (10, 60, "int"),
    "hold_bars": (2, 12, "int"),
}


def _session_return_since_open(df, hora_apertura=8):
    """Retorno acumulado desde la apertura de sesión europea (08:00) hasta cada barra,
    reiniciándose cada día. Usa solo close de barras ya cerradas."""
    idx = df.index
    day = idx.normalize()
    is_open_bar = (idx.hour == hora_apertura) & (idx.minute == 0)

    # precio de apertura de sesión europea de cada día (close de la barra de las 08:00)
    open_price = pd.Series(np.where(is_open_bar, df["close"].values, np.nan), index=idx)
    open_price = open_price.groupby(day).transform(lambda s: s.ffill())

    ret = df["close"] / open_price - 1.0
    # antes de las 08:00 no hay referencia válida
    ret = ret.where(idx.hour >= hora_apertura)
    return ret


def indicators(df, hora_corte, umbral_ret, n_sesiones, hold_bars):
    idx = df.index
    day = idx.normalize()

    ret_sesion = _session_return_since_open(df, hora_apertura=8)

    # Solo nos interesa el valor de esta serie en la barra hora_corte:30 de cada día
    is_cut_bar = (idx.hour == hora_corte) & (idx.minute == 30)

    ret_en_corte = pd.Series(np.where(is_cut_bar, ret_sesion.values, np.nan), index=idx)
    # propagar hacia adelante dentro del día el valor fijado en la barra de corte
    ret_en_corte = ret_en_corte.groupby(day).transform(lambda s: s.ffill())

    # Serie diaria (un valor por día) del retorno en la barra de corte, tomado
    # únicamente de la barra de corte real (sin ffill) para construir la media/std históricas.
    ret_en_corte_diario = pd.Series(np.where(is_cut_bar, ret_sesion.values, np.nan), index=idx)
    ret_diario_por_dia = ret_en_corte_diario.groupby(day).transform("max")  # un solo valor no-nan por día
    # tabla día -> valor (para rolling sobre sesiones cerradas)
    daily_vals = ret_diario_por_dia.groupby(day).first()

    media_hist = daily_vals.rolling(n_sesiones, min_periods=n_sesiones).mean().shift(1)
    std_hist = daily_vals.rolling(n_sesiones, min_periods=n_sesiones).std().shift(1)

    media_hist_barra = media_hist.reindex(day).values
    std_hist_barra = std_hist.reindex(day).values

    media_hist_barra = pd.Series(media_hist_barra, index=idx)
    std_hist_barra = pd.Series(std_hist_barra, index=idx)

    z_score = (ret_en_corte - media_hist_barra) / std_hist_barra.replace(0, np.nan)

    out = pd.DataFrame(index=idx)
    out["ret_sesion"] = ret_sesion
    out["ret_en_corte"] = ret_en_corte
    out["media_hist_ret_corte"] = media_hist_barra
    out["std_hist_ret_corte"] = std_hist_barra
    out["z_score_arranque_bajista"] = z_score
    out["is_cut_bar"] = is_cut_bar.astype(int)
    return out


def generate_signals(df, hora_corte, umbral_ret, n_sesiones, hold_bars):
    ind = indicators(df, hora_corte, umbral_ret, n_sesiones, hold_bars)

    idx = df.index
    is_cut_bar = ind["is_cut_bar"].astype(bool)

    condicion_bajista = ind["z_score_arranque_bajista"] < -umbral_ret
    entries = (is_cut_bar & condicion_bajista).fillna(False)

    entry_positions = np.flatnonzero(entries.values)
    exits = pd.Series(False, index=idx)
    n = len(idx)
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits