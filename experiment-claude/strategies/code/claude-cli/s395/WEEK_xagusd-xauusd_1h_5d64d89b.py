import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (50, 800, "int"),
    "hold_bars": (1, 15, "int"),
}


def _common_frame(df_a, df_b):
    common_idx = df_a.index.intersection(df_b.index)
    common_idx = common_idx.sort_values()
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]
    return common_idx, close_a, close_b


def indicators(df_a, df_b, ma_len, hold_bars):
    common_idx, close_a, close_b = _common_frame(df_a, df_b)

    # ratio = plata / oro, sobre barras comunes a ambos instrumentos
    ratio = close_a / close_b
    ratio_ma = ratio.rolling(window=ma_len, min_periods=ma_len).mean()

    # id de semana ISO (anio*100+semana) calculado con el timestamp de la
    # propia barra: no usa ninguna barra futura.
    iso_year = pd.Index(common_idx).isocalendar().year.values
    iso_week = pd.Index(common_idx).isocalendar().week.values
    week_id = pd.Series(iso_year * 100 + iso_week, index=common_idx)

    # Una barra es "primera barra de la semana" (reapertura) si su propia
    # semana difiere de la semana de la barra INMEDIATAMENTE ANTERIOR
    # (shift(1), es decir informacion ya materializada). Esto identifica,
    # sin usar ninguna barra futura, el instante de reapertura tras el
    # cierre semanal: la barra previa (la ultima cotizada de la semana
    # pasada) ya quedo fijada cuando llega la barra de reapertura.
    prev_week_id = week_id.shift(1)
    is_reopen_bar = (week_id != prev_week_id) & prev_week_id.notna()

    df = pd.DataFrame(
        {
            "ratio": ratio,
            "ratio_ma": ratio_ma,
            "week_id": week_id,
            "is_reopen_bar": is_reopen_bar,
        },
        index=common_idx,
    )
    return df


def generate_signals(df_a, df_b, ma_len, hold_bars):
    ind = indicators(df_a, df_b, ma_len, hold_bars)

    ratio = ind["ratio"]
    ratio_ma = ind["ratio_ma"]
    is_reopen_bar = ind["is_reopen_bar"].fillna(False)

    # En la barra de reapertura evaluamos el estado del ratio TAL COMO
    # QUEDO FIJADO en la ultima barra ya cotizada de la semana anterior
    # (shift(1) sobre barras materializadas, nunca la propia barra de
    # reapertura ni nada posterior a ella).
    prev_ratio = ratio.shift(1)
    prev_ratio_ma = ratio_ma.shift(1)
    valid_prev = prev_ratio.notna() & prev_ratio_ma.notna()

    spread_barato = is_reopen_bar & valid_prev & (prev_ratio < prev_ratio_ma)
    spread_caro = is_reopen_bar & valid_prev & (prev_ratio > prev_ratio_ma)

    entradas_largo = spread_barato.fillna(False)
    entradas_corto = spread_caro.fillna(False)

    # Salida incondicional por tiempo: hold_bars barras despues de la barra
    # de reapertura en la que se abrio la posicion. shift(hold_bars) con
    # hold_bars > 0 solo trae informacion de barras PASADAS (la propia
    # barra de entrada), nunca del futuro.
    salidas_largo = entradas_largo.shift(hold_bars, fill_value=False)
    salidas_corto = entradas_corto.shift(hold_bars, fill_value=False)

    salidas_largo = salidas_largo.astype(bool)
    salidas_corto = salidas_corto.astype(bool)
    entradas_largo = entradas_largo.astype(bool)
    entradas_corto = entradas_corto.astype(bool)

    # Garantizar exclusividad estricta entre las cuatro series en cada barra.
    entradas_corto = entradas_corto & ~entradas_largo
    salidas_largo = salidas_largo & ~entradas_largo & ~entradas_corto
    salidas_corto = salidas_corto & ~entradas_largo & ~entradas_corto & ~salidas_largo

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto