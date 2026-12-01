import numpy as np
import pandas as pd

# Horas UTC estructurales (no forman parte de PARAM_SPACE porque no son
# parametros libres a optimizar, sino la definicion del propio fenomeno:
# el tramo horario de liquidez sostenida de Nueva York en xagusd).
NY_CLOSE_HOUR = 20   # barra 20:00-21:00 UTC: ultima barra completa antes
                      # de que el libro de Nueva York se adelgace.
NY_REOPEN_HOUR = 13  # barra 13:00-14:00 UTC: reapertura de la liquidez
                      # plena de Nueva York.

PARAM_SPACE = {
    "k": (5, 30, "int"),
    "part_mult": (1.0, 4.0, "float"),
    "rango_max": (0.005, 0.05, "float"),
    "hold_bars": (1, 6, "int"),
    "max_bars": (6, 20, "int"),
}


def indicators(df, k, part_mult, rango_max, hold_bars, max_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    k = int(k)

    # Volumen (tics) acumulado en las ultimas k barras hasta cada barra t.
    vol_sum = volume.rolling(k, min_periods=k).sum()

    # Rango normalizado de la ventana de k barras.
    rango_norm = (
        high.rolling(k, min_periods=k).max() - low.rolling(k, min_periods=k).min()
    ) / close

    hour = pd.Series(df.index.hour, index=df.index)
    ny_close_mask = hour == NY_CLOSE_HOUR

    # Mediana historica de vol_sum, muestreada SOLO en las barras de cierre
    # de Nueva York (una por dia), usando exclusivamente dias anteriores
    # (shift(1)) para no filtrar informacion del propio dia evaluado.
    vol_sum_at_close = vol_sum.where(ny_close_mask).dropna()
    median_hist = vol_sum_at_close.rolling(20, min_periods=5).median().shift(1)
    # Se propaga hacia adelante (ffill): en cada barra se conoce el ultimo
    # umbral calculado con datos estrictamente pasados, nunca futuros.
    median_full = median_hist.reindex(df.index).ffill()

    participation_ratio = vol_sum / median_full

    out = pd.DataFrame(index=df.index)
    out["vol_sum"] = vol_sum
    out["rango_norm"] = rango_norm
    out["median_vol_sum"] = median_full
    out["participation_ratio"] = participation_ratio
    return out


def generate_signals(df, k, part_mult, rango_max, hold_bars, max_bars):
    k = int(k)
    hold_bars = int(hold_bars)
    max_bars = int(max_bars)

    ind = indicators(df, k, part_mult, rango_max, hold_bars, max_bars)

    hour = pd.Series(df.index.hour, index=df.index)
    ny_close_mask = hour == NY_CLOSE_HOUR
    ny_reopen_mask = hour == NY_REOPEN_HOUR

    valid = ind["participation_ratio"].notna() & ind["rango_norm"].notna()

    entries = (
        ny_close_mask
        & valid
        & (ind["participation_ratio"] >= part_mult)
        & (ind["rango_norm"] <= rango_max)
    )
    entries = entries.fillna(False)

    n = len(df)
    pos = np.arange(n)

    # Posicion (indice entero) de la ultima entrada conocida hasta cada
    # barra, propagada solo hacia adelante (causal, sin adelantar datos).
    entry_pos_series = pd.Series(np.where(entries.values, pos, np.nan), index=df.index)
    last_entry_pos = entry_pos_series.ffill()
    has_entry = last_entry_pos.notna()

    bars_since_entry = pd.Series(pos, index=df.index) - last_entry_pos

    # Cuenta de barras de reapertura (ny_reopen_mask) transcurridas desde
    # la ultima entrada: se reinicia en cada nueva entrada.
    grp = last_entry_pos.fillna(-1.0).values
    reopen_flag = pd.Series(np.where(ny_reopen_mask.values, 1, 0), index=df.index)
    reopen_cum = reopen_flag.groupby(grp).cumsum()

    exit_target = ny_reopen_mask & has_entry & (reopen_cum == hold_bars)
    exit_hard = has_entry & (bars_since_entry >= max_bars)

    exits = (exit_target | exit_hard).fillna(False)

    return entries.astype(bool), exits.astype(bool)