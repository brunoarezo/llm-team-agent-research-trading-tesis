import pandas as pd
import numpy as np

PARAM_SPACE = {
    "or_bars": (1, 6, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "vol_n": (5, 30, "int"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, or_bars, vol_mult, vol_n, hold_max):
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    session_date = df.index.normalize()
    bar_pos = df.groupby(session_date).cumcount()
    is_or = bar_pos < or_bars

    # Rango de apertura: máximo/mínimo expandido de las primeras `or_bars`
    # barras de cada sesión, propagado hacia adelante dentro de la misma
    # sesión (expanding().max/min ignora los NaN de fuera de la ventana,
    # por lo que el último valor calculado queda "congelado" y disponible
    # para las barras posteriores sin usar información futura).
    or_high = high.where(is_or).groupby(session_date).transform(
        lambda s: s.expanding().max()
    )
    or_low = low.where(is_or).groupby(session_date).transform(
        lambda s: s.expanding().min()
    )

    # Volumen de tics medio de las `vol_n` barras PREVIAS (shift(1) evita
    # incluir la barra actual en su propio promedio de referencia).
    vol_avg = volume.rolling(vol_n, min_periods=vol_n).mean().shift(1)
    vol_ratio = volume / vol_avg

    # Última barra regular de la sesión de contado americana (30min que
    # abre a las 15:30 y cierra a las 16:00 hora del este). Es un dato
    # de calendario conocido de antemano, no depende de barras futuras.
    is_session_close = (df.index.hour == 15) & (df.index.minute == 30)

    out = pd.DataFrame(
        {
            "bar_pos": bar_pos.astype(float).values,
            "or_high": or_high.values,
            "or_low": or_low.values,
            "vol_avg": vol_avg.values,
            "vol_ratio": vol_ratio.values,
            "is_session_close": is_session_close.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, or_bars, vol_mult, vol_n, hold_max):
    ind = indicators(df, or_bars, vol_mult, vol_n, hold_max)
    session_date = df.index.normalize()

    work = pd.DataFrame(
        {
            "close": df["close"].values,
            "or_high": ind["or_high"].values,
            "or_low": ind["or_low"].values,
            "volume": df["volume"].values,
            "vol_avg": ind["vol_avg"].values,
            "is_or": (ind["bar_pos"] < or_bars).values,
            "is_session_close": ind["is_session_close"].astype(bool).values,
        },
        index=df.index,
    )

    def _session_signals(g):
        n = len(g)
        close = g["close"].values
        or_high = g["or_high"].values
        or_low = g["or_low"].values
        volume = g["volume"].values
        vol_avg = g["vol_avg"].values
        is_or = g["is_or"].values
        is_close_bar = g["is_session_close"].values

        entries = np.zeros(n, dtype=bool)
        exits = np.zeros(n, dtype=bool)

        in_position = False
        entry_i = -1

        for i in range(n):
            if not in_position:
                if (
                    (not is_or[i])
                    and not np.isnan(or_high[i])
                    and not np.isnan(vol_avg[i])
                    and close[i] > or_high[i]
                    and volume[i] >= vol_mult * vol_avg[i]
                ):
                    entries[i] = True
                    in_position = True
                    entry_i = i
            else:
                bars_held = i - entry_i
                hit_stop = (not np.isnan(or_low[i])) and (close[i] < or_low[i])
                if hit_stop or bars_held >= hold_max or is_close_bar[i]:
                    exits[i] = True
                    in_position = False

        if in_position:
            exits[-1] = True

        return pd.DataFrame({"entries": entries, "exits": exits}, index=g.index)

    sig = work.groupby(session_date, group_keys=False).apply(_session_signals)
    sig = sig.reindex(df.index)

    entries = sig["entries"].fillna(False).astype(bool)
    exits = sig["exits"].fillna(False).astype(bool)

    return entries, exits