import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_len": (20, 1200, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "z_stop": (2.5, 8.0, "float"),
    "impact_lag": (2, 30, "int"),
}


def _spread_and_z(df_a, df_b, z_len):
    close_a = df_a["close"]
    close_b = df_b["close"]
    spread = np.log(close_a) - np.log(close_b)
    mean = spread.rolling(z_len, min_periods=z_len).mean()
    std = spread.rolling(z_len, min_periods=z_len).std()
    z = (spread - mean) / std
    return spread, mean, std, z


def indicators(df_a, df_b, z_len, z_entry, z_exit, z_stop, impact_lag):
    spread, mean, std, z = _spread_and_z(df_a, df_b, z_len)

    dev = (spread - mean).abs()
    recent_move = (spread - spread.shift(impact_lag)).abs()
    # fraccion de la desviacion total explicada por el movimiento reciente
    impact_ratio = recent_move / dev.replace(0.0, np.nan)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["dev"] = dev
    out["recent_move"] = recent_move
    out["impact_ratio"] = impact_ratio
    return out


def generate_signals(df_a, df_b, z_len, z_entry, z_exit, z_stop, impact_lag):
    # impact_frac fijo e intermedio: no es un parametro libre adicional
    # (ya tenemos 5 parametros declarados); se usa un valor central razonable.
    impact_frac = 0.6

    ind = indicators(df_a, df_b, z_len, z_entry, z_exit, z_stop, impact_lag)
    z = ind["z"]
    impact_ratio = ind["impact_ratio"]

    valid = z.notna() & impact_ratio.notna()
    is_recent_impact = valid & (impact_ratio > impact_frac)

    cheap = valid & is_recent_impact & (z < -z_entry)
    expensive = valid & is_recent_impact & (z > z_entry)

    entries_long = cheap & (~expensive)
    entries_short = expensive & (~cheap)

    # Asegurar exclusividad estricta por construccion (ya se excluyen arriba,
    # pero reforzamos por si hay NaNs raros)
    both = entries_long & entries_short
    entries_long = entries_long & (~both)
    entries_short = entries_short & (~both)

    exits_long = valid & (z >= -z_exit)
    exits_short = valid & (z <= z_exit)

    # Stop: el spread se extendio mas alla de z_stop en contra de la posicion
    # (para long: z sigue cayendo por debajo de -z_stop; para short: z sube
    # por encima de z_stop). Se fusiona con la salida normal.
    stop_long = valid & (z < -z_stop)
    stop_short = valid & (z > z_stop)

    exits_long = exits_long | stop_long
    exits_short = exits_short | stop_short

    entries_long = entries_long.fillna(False)
    exits_long = exits_long.fillna(False)
    entries_short = entries_short.fillna(False)
    exits_short = exits_short.fillna(False)

    return entries_long, exits_long, entries_short, exits_short