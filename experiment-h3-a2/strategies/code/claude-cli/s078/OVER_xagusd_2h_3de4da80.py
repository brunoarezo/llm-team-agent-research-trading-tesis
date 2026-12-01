import pandas as pd
import numpy as np

PARAM_SPACE = {
    "factor_f": (1.0, 3.0, "float"),
    "n_ref": (5, 30, "int"),
    "hora_min_viernes": (6, 22, "int"),
    "gap_horas": (12.0, 72.0, "float"),
}


def indicators(df, factor_f, n_ref, hora_min_viernes, gap_horas):
    idx = pd.DatetimeIndex(df.index)

    weekday = pd.Series(idx.weekday, index=df.index)
    hour = pd.Series(idx.hour, index=df.index)

    # Barra candidata a "cierre de viernes": viernes (weekday==4) y hora tardía.
    is_candidate = (weekday == 4) & (hour >= hora_min_viernes)

    volume = df["volume"].astype(float)

    # Media de volumen calculada solo sobre el subconjunto de barras candidatas
    # (barras equivalentes de viernes previos), usando exclusivamente historia
    # pasada: rolling sobre el subconjunto ordenado cronológicamente + shift(1)
    # para excluir la barra actual de su propia referencia.
    candidate_volume = volume.loc[is_candidate]
    ref_on_candidates = (
        candidate_volume.rolling(window=n_ref, min_periods=1).mean().shift(1)
    )

    ref_mean = pd.Series(np.nan, index=df.index)
    ref_mean.loc[is_candidate] = ref_on_candidates

    volume_ratio = volume / ref_mean

    # Salto temporal respecto a la barra anterior (causal: solo pasado y presente).
    time_delta = idx.to_series().diff()
    time_gap_hours = time_delta.dt.total_seconds() / 3600.0
    time_gap_hours = pd.Series(time_gap_hours.values, index=df.index)

    out = pd.DataFrame(
        {
            "weekday": weekday,
            "hour": hour,
            "is_candidate": is_candidate.astype(float),
            "ref_mean_volume": ref_mean,
            "volume_ratio": volume_ratio,
            "time_gap_hours": time_gap_hours,
        },
        index=df.index,
    )
    return out


def generate_signals(df, factor_f, n_ref, hora_min_viernes, gap_horas):
    ind = indicators(df, factor_f, n_ref, hora_min_viernes, gap_horas)

    entries = (
        (ind["is_candidate"] > 0.5)
        & ind["ref_mean_volume"].notna()
        & (ind["volume_ratio"] >= factor_f)
    )
    entries = entries.fillna(False)

    exits = ind["time_gap_hours"] >= gap_horas
    exits = exits.fillna(False)

    return entries, exits