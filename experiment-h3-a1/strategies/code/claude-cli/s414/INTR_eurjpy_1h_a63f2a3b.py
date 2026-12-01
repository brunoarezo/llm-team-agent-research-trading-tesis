import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_corte": (3, 12, "int"),
    "n_dias": (5, 60, "int"),
    "estrechez": (0.3, 1.2, "float"),
    "hold_bars": (1, 8, "int"),
}


def _asian_day_stats(df, hora_corte):
    """Agrega, por día, estadísticos calculados SOLO con barras asiáticas ya
    cerradas (hour < hora_corte). Devuelve series indexadas por día."""
    hour = df.index.hour
    day = df.index.normalize()

    asian_mask = hour < hora_corte

    tmp = pd.DataFrame({
        "day": day,
        "open": df["open"],
        "high": df["high"],
        "low": df["low"],
        "close": df["close"],
    })
    tmp = tmp[asian_mask]

    grp = tmp.groupby("day")
    asian_open = grp["open"].first()
    asian_close = grp["close"].last()
    asian_high = grp["high"].max()
    asian_low = grp["low"].min()

    rango_asia_day = (asian_high - asian_low) / asian_close
    ret_asia_day = asian_close / asian_open - 1.0

    return rango_asia_day, ret_asia_day


def indicators(df, hora_corte, n_dias, estrechez, hold_bars):
    hour = df.index.hour
    day = df.index.normalize()

    rango_asia_day, ret_asia_day = _asian_day_stats(df, hora_corte)

    # rango_tipico: media móvil de los últimos n_dias días de rango_asia_day,
    # desplazada un día completo (shift(1)) para no usar el propio día.
    rango_tipico_day = rango_asia_day.rolling(n_dias, min_periods=n_dias).mean().shift(1)

    # Mapeamos los valores a nivel-día hacia el índice intradía, pero SOLO
    # los dejamos visibles en la barra de corte (hora == hora_corte); en el
    # resto de las barras del día no tiene sentido exponerlos porque la
    # ventana asiática de ese día aún no cerró (o ya se usó y no vuelve a
    # aplicar). Esto evita exponer información futura en barras anteriores.
    rango_asia = pd.Series(np.nan, index=df.index)
    ret_asia = pd.Series(np.nan, index=df.index)
    rango_tipico = pd.Series(np.nan, index=df.index)

    entry_bar_mask = hour == hora_corte

    day_to_rango_asia = rango_asia_day.reindex(day[entry_bar_mask]).values
    day_to_ret_asia = ret_asia_day.reindex(day[entry_bar_mask]).values
    day_to_rango_tipico = rango_tipico_day.reindex(day[entry_bar_mask]).values

    rango_asia.loc[entry_bar_mask] = day_to_rango_asia
    ret_asia.loc[entry_bar_mask] = day_to_ret_asia
    rango_tipico.loc[entry_bar_mask] = day_to_rango_tipico

    out = pd.DataFrame({
        "rango_asia": rango_asia,
        "ret_asia": ret_asia,
        "rango_tipico": rango_tipico,
    }, index=df.index)

    return out


def generate_signals(df, hora_corte, n_dias, estrechez, hold_bars):
    ind = indicators(df, hora_corte, n_dias, estrechez, hold_bars)

    hour = df.index.hour
    day = df.index.normalize()

    entry_bar_mask = hour == hora_corte

    cond = (
        entry_bar_mask
        & ind["rango_asia"].notna()
        & ind["rango_tipico"].notna()
        & (ind["rango_asia"] <= estrechez * ind["rango_tipico"])
        & (ind["ret_asia"] <= 0.0)
    )

    entries = cond.fillna(False)
    entries = entries.astype(bool)

    exits = pd.Series(False, index=df.index)

    if entries.any():
        # Para cada día, la posición (entera) de su última barra.
        positions = pd.Series(np.arange(len(df)), index=df.index)
        day_last_pos = positions.groupby(day).transform("max")

        entry_positions = positions[entries]
        day_last_for_entry = day_last_pos[entries]

        raw_exit_pos = entry_positions.values + hold_bars
        capped_exit_pos = np.minimum(raw_exit_pos, day_last_for_entry.values)
        capped_exit_pos = np.minimum(capped_exit_pos, len(df) - 1)

        exits.iloc[np.unique(capped_exit_pos)] = True

    return entries, exits