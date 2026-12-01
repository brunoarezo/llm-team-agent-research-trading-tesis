import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (7, 12, "int"),
    "hora_sesion_ini": (6, 8, "int"),
    "umbral_ret": (-0.0030, 0.0005, "float"),
    "hold_bars": (2, 8, "int"),
    "take_r": (0.5, 3.0, "float"),
}


def _session_return(df, hora_sesion_ini, hora_entrada):
    """Retorno de la sesión europea cerrada previa a hora_entrada,
    calculado únicamente con barras ya cerradas."""
    hours = df.index.hour

    # Precio de cierre de la barra inmediatamente anterior a hora_entrada
    # (última barra cerrada antes de la entrada) y precio de apertura
    # de la sesión (hora_sesion_ini) del mismo día.
    close_prev = df["close"].where(hours == (hora_entrada - 1) % 24)
    close_prev = close_prev.ffill()

    open_sesion = df["open"].where(hours == hora_sesion_ini)
    open_sesion = open_sesion.ffill()

    ret = (close_prev - open_sesion) / open_sesion
    return ret


def indicators(df, hora_entrada, hora_sesion_ini, umbral_ret, hold_bars, take_r):
    hours = df.index.index if False else df.index.hour

    sesion_ret = _session_return(df, hora_sesion_ini, hora_entrada)

    # ATR de la ventana previa (rolling, solo con datos pasados)
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=hold_bars, min_periods=1).mean()

    is_entry_hour = (hours == hora_entrada).astype(int)

    out = pd.DataFrame(
        {
            "session_return": sesion_ret,
            "atr": atr,
            "is_entry_hour": is_entry_hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, hora_sesion_ini, umbral_ret, hold_bars, take_r):
    ind = indicators(df, hora_entrada, hora_sesion_ini, umbral_ret, hold_bars, take_r)

    hours = df.index.hour
    is_entry_hour = hours == hora_entrada
    session_weak = ind["session_return"] < umbral_ret

    entries = is_entry_hour & session_weak
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.to_numpy())[0]
    close_vals = df["close"].to_numpy()
    atr_vals = ind["atr"].to_numpy()

    for i in entry_idx:
        entry_price = close_vals[i]
        atr_ref = atr_vals[i]
        if not np.isfinite(atr_ref) or atr_ref <= 0:
            atr_ref = np.nan

        exit_pos = min(i + hold_bars, n - 1)

        # Revisa barras intermedias por take-profit basado en ATR,
        # usando solo información disponible hasta esa barra (cierre).
        for j in range(i + 1, min(i + hold_bars, n - 1) + 1):
            if np.isfinite(atr_ref):
                cum_ret = (close_vals[j] - entry_price) / entry_price
                target = take_r * (atr_ref / entry_price)
                if cum_ret >= target:
                    exit_pos = j
                    break

        exits.iloc[exit_pos] = True

    return entries, exits