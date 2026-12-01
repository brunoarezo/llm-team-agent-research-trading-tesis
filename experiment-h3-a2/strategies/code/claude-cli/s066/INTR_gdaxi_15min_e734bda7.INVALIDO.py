import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Patron intradia: arrastre de la ventana de solape UE/EEUU sobre el DAX.
#
# El contrato solo entrega el propio dataframe de gdaxi (OHLCV), sin una
# serie externa de sp500. Para respetar esa restriccion, el "tono
# americano trasladado" se aproxima con el propio movimiento del gdaxi
# DENTRO de la ventana en la que Wall Street ya cotiza (desde la barra
# previa a la apertura de EEUU hasta la barra de corte), y se compara
# contra el movimiento del gdaxi ANTES de esa ventana (tramo de mañana
# europea, sin influencia americana todavia). Son dos tramos horarios
# distintos del mismo instrumento: la comparacion nunca degenera en
# "una variable contra si misma", que era la causa de que el intento
# anterior no disparase nunca.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "n_dias": (10, 60, "int"),          # dias previos para el std de R
    "umbral_r": (0.5, 3.0, "float"),    # umbral de R en desviaciones tipicas
    "bar_apertura_us": (15, 35, "int"), # barra (0-indexed) proxy de apertura US
    "n_barras_corte": (1, 8, "int"),    # barras tras la apertura US hasta el corte
    "hold_bars": (1, 20, "int"),        # barras maximas en posicion
}


def _compute_core(df, n_dias, umbral_r, bar_apertura_us, n_barras_corte, hold_bars):
    n_dias = int(round(n_dias))
    idx_us = int(round(bar_apertura_us))
    n_corte = int(round(n_barras_corte))
    hold_bars = int(round(hold_bars))
    idx_us = max(idx_us, 1)
    n_corte = max(n_corte, 1)
    idx_corte = idx_us + n_corte
    idx_entry = idx_corte + 1

    dates = df.index.normalize()
    date_series = pd.Series(dates, index=df.index)
    bar_pos = df.groupby(dates).cumcount()

    close = df["close"]
    session_open = df.groupby(dates)["open"].transform("first")
    bars_per_day = df.groupby(dates)["close"].transform("size")

    # precio de referencia justo antes de la apertura de EEUU (tramo de mañana)
    is_pre_us = bar_pos == (idx_us - 1)
    close_pre_us = close.where(is_pre_us).groupby(dates).ffill()

    # precio en la barra de corte (dentro de la ventana de solape)
    is_corte = bar_pos == idx_corte
    close_corte = close.where(is_corte).groupby(dates).ffill()

    ret_manana = close_pre_us / session_open - 1.0
    R = close_corte / close_pre_us - 1.0

    # serie diaria de R (un valor por dia, tomado en su barra de corte)
    R_en_corte = R.where(is_corte)
    daily_R = R_en_corte.groupby(dates).first()

    # std historico de R usando solo dias PREVIOS (shift evita mirar el dia actual)
    rolling_std = daily_R.rolling(window=n_dias, min_periods=n_dias).std().shift(1)
    threshold_std = date_series.map(rolling_std)
    threshold = umbral_r * threshold_std

    entry_bar = bar_pos == idx_entry
    exit_by_hold = bar_pos == (idx_entry + hold_bars)
    exit_by_close = bar_pos == (bars_per_day - 1)

    cond_fuerza = R > threshold
    cond_rezago = ret_manana < R

    entries = (entry_bar & cond_fuerza & cond_rezago & threshold_std.notna()).fillna(False)
    exits = (exit_by_hold | exit_by_close).fillna(False)

    out = pd.DataFrame(
        {
            "bar_pos": bar_pos,
            "session_open": session_open,
            "close_pre_us": close_pre_us,
            "close_corte": close_corte,
            "ret_manana": ret_manana,
            "R": R,
            "threshold_std": threshold_std,
            "threshold": threshold,
        },
        index=df.index,
    )
    return out, entries, exits


def indicators(df, n_dias, umbral_r, bar_apertura_us, n_barras_corte, hold_bars):
    out, _, _ = _compute_core(
        df, n_dias, umbral_r, bar_apertura_us, n_barras_corte, hold_bars
    )
    return out


def generate_signals(df, n_dias, umbral_r, bar_apertura_us, n_barras_corte, hold_bars):
    _, entries, exits = _compute_core(
        df, n_dias, umbral_r, bar_apertura_us, n_barras_corte, hold_bars
    )
    return entries.astype(bool), exits.astype(bool)