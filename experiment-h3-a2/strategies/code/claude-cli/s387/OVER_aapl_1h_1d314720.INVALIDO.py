import pandas as pd
import numpy as np
import math

# Horas fijas del esquema de sesion regular para barras horarias de AAPL
# (NYSE 9:30-16:00 ET -> barras horarias con "hora de inicio" 9,10,...,15).
# Son propiedades del propio timestamp de la barra, nunca derivadas de filas
# futuras, por lo que no introducen look-ahead.
_CLOSE_HOUR = 15
_OPEN_HOUR = 9

PARAM_SPACE = {
    "vol_lookback": (5, 60, "int"),
    "vol_pct": (0.1, 0.9, "float"),
    "n_adv": (2, 8, "int"),
    "cool_bars": (3, 100, "int"),
}


def _session_flags(df):
    """Devuelve (is_open_bar, is_close_bar), ambas booleanas causales."""
    dates = pd.Series(df.index.date, index=df.index)
    prev_dates = dates.shift(1)
    is_open_bar = dates.ne(prev_dates)  # primera barra del dia (comparacion hacia atras, segura)
    is_close_bar = pd.Series(df.index.hour == _CLOSE_HOUR, index=df.index)
    return is_open_bar, is_close_bar


def _realized_vol_and_rank(df, vol_lookback, is_close_bar):
    """Calcula vol realizada y su percentil historico de forma estrictamente causal."""
    close = df["close"]

    # Serie compacta solo con los cierres de sesion (una observacion por dia habil)
    close_at_close = close.where(is_close_bar)
    compact_close = close_at_close.dropna()

    # Retorno de cierre a cierre, usando solo informacion pasada/actual
    session_ret = compact_close.pct_change()

    # Desviacion tipica movil sobre las ultimas vol_lookback sesiones (ventana trasera)
    realized_vol_compact = session_ret.rolling(window=vol_lookback, min_periods=vol_lookback).std()

    # Percentil expandido: posicion del valor actual dentro de SU PROPIA historia
    # hasta ese instante (expanding = solo pasado + presente, nunca futuro)
    def _expanding_rank(x):
        return (x.values <= x.values[-1]).mean()

    vol_rank_compact = realized_vol_compact.expanding(min_periods=vol_lookback).apply(
        _expanding_rank, raw=False
    )

    # Se vuelve a alinear con el indice completo propagando hacia adelante
    # (ffill = llevar el ultimo valor CONOCIDO hacia el futuro; nunca bfill)
    realized_vol = realized_vol_compact.reindex(df.index).ffill()
    vol_rank = vol_rank_compact.reindex(df.index).ffill()

    return realized_vol, vol_rank


def indicators(df, vol_lookback, vol_pct, n_adv, cool_bars):
    is_open_bar, is_close_bar = _session_flags(df)
    realized_vol, vol_rank = _realized_vol_and_rank(df, vol_lookback, is_close_bar)

    low_vol_regime = vol_rank < vol_pct

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_rank"] = vol_rank
    out["low_vol_regime"] = low_vol_regime.astype(float)
    out["is_close_bar"] = is_close_bar.astype(float)
    out["is_open_bar"] = is_open_bar.astype(float)
    # Estos dos no dependen del path de ejecucion secuencial (n_adv/cool_bars
    # si lo hacen, se exponen via generate_signals); se incluyen para que
    # mover esos parametros sea verificable en las columnas de entradas/salidas.
    out["n_adv_param"] = float(n_adv)
    out["cool_bars_param"] = float(cool_bars)
    return out


def generate_signals(df, vol_lookback, vol_pct, n_adv, cool_bars):
    is_open_bar, is_close_bar = _session_flags(df)
    realized_vol, vol_rank = _realized_vol_and_rank(df, vol_lookback, is_close_bar)
    low_vol_regime = (vol_rank < vol_pct).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = df["close"].values
    open_vals = df["open"].values
    open_flags = is_open_bar.values
    close_flags = is_close_bar.values
    low_vol_vals = low_vol_regime.values

    position_open = False
    entry_price = np.nan
    consecutive_losses = 0
    cooldown_remaining = 0

    for i in range(n):
        # 1) Si hay posicion abierta y esta es la primera barra del dia -> salida
        if position_open and open_flags[i]:
            trade_ret = (open_vals[i] / entry_price) - 1.0
            exits[i] = True
            position_open = False
            if trade_ret < 0:
                consecutive_losses += 1
            else:
                consecutive_losses = 0
            if consecutive_losses >= n_adv:
                cooldown_remaining = cool_bars
                consecutive_losses = 0

        # 2) Consumir cooldown bar a bar
        if cooldown_remaining > 0:
            cooldown_remaining -= 1

        # 3) Posible entrada en la barra de cierre de sesion
        if (
            close_flags[i]
            and bool(low_vol_vals[i])
            and cooldown_remaining == 0
            and not position_open
        ):
            entries[i] = True
            position_open = True
            entry_price = close_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits