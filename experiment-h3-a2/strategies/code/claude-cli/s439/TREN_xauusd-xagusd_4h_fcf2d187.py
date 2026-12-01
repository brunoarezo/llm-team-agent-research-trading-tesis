import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ratio_len": (20, 150, "int"),
    "exit_len": (5, 40, "int"),
    "ema_len": (10, 80, "int"),
    "min_slope": (0.0, 0.002, "float"),
}


def _common_ratio(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]
    r = np.log(close_a) - np.log(close_b)
    return r


def indicators(df_a, df_b, ratio_len, exit_len, ema_len, min_slope):
    r = _common_ratio(df_a, df_b)

    # Canales de Donchian del ratio, calculados SOLO con información hasta
    # la barra anterior (shift(1)) para no usar el cierre actual en su propio
    # umbral de ruptura.
    donchian_high_entry = r.rolling(ratio_len).max().shift(1)
    donchian_low_entry = r.rolling(ratio_len).min().shift(1)

    donchian_high_exit = r.rolling(exit_len).max().shift(1)
    donchian_low_exit = r.rolling(exit_len).min().shift(1)

    ema_r = r.ewm(span=ema_len, adjust=False).mean()

    slope_window = max(1, int(ema_len // 4))
    slope = (ema_r - ema_r.shift(slope_window)) / slope_window

    out = pd.DataFrame(
        {
            "r": r,
            "ema_r": ema_r,
            "slope": slope,
            "donchian_high_entry": donchian_high_entry,
            "donchian_low_entry": donchian_low_entry,
            "donchian_high_exit": donchian_high_exit,
            "donchian_low_exit": donchian_low_exit,
        },
        index=r.index,
    )
    out.attrs["min_slope"] = min_slope
    return out


def generate_signals(df_a, df_b, ratio_len, exit_len, ema_len, min_slope):
    ind = indicators(df_a, df_b, ratio_len, exit_len, ema_len, min_slope)

    r = ind["r"]
    ema_r = ind["ema_r"]
    slope = ind["slope"]
    donchian_high_entry = ind["donchian_high_entry"]
    donchian_low_entry = ind["donchian_low_entry"]
    donchian_high_exit = ind["donchian_high_exit"]
    donchian_low_exit = ind["donchian_low_exit"]

    valid = (
        r.notna()
        & ema_r.notna()
        & slope.notna()
        & donchian_high_entry.notna()
        & donchian_low_entry.notna()
        & donchian_high_exit.notna()
        & donchian_low_exit.notna()
    )

    # Ruptura al alza del canal del ratio: spread BARATO -> largo del spread
    # (comprar xauusd, vender xagusd).
    raw_long_entry = (
        valid
        & (r > donchian_high_entry)
        & (r > ema_r)
        & (slope > min_slope)
    )

    # Ruptura a la baja del canal del ratio: spread CARO (desde el lado
    # contrario) -> corto del spread.
    raw_short_entry = (
        valid
        & (r < donchian_low_entry)
        & (r < ema_r)
        & (slope < -min_slope)
    )

    # Exclusividad estricta entre entradas largas y cortas en la misma barra.
    entradas_largo = raw_long_entry & ~raw_short_entry
    entradas_corto = raw_short_entry & ~raw_long_entry

    # Salida de largo: canal de salida (más corto) roto a la baja, o el ratio
    # cae por debajo de su EMA.
    raw_long_exit = valid & ((r < donchian_low_exit) | (r < ema_r))

    # Salida de corto: canal de salida roto al alza, o el ratio sube por
    # encima de su EMA.
    raw_short_exit = valid & ((r > donchian_high_exit) | (r > ema_r))

    salidas_largo = raw_long_exit & ~entradas_largo
    salidas_corto = raw_short_exit & ~entradas_corto

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto