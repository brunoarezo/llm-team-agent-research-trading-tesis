"""Las aprobadas, con lo justo para presentarlas juntas.

El caso que más importa está en el recorte de la tesis: el texto real trae
abreviaturas con punto, y cortar en el primero parte la frase por la mitad.
"""
import json

import pytest

from team_agent.analysis.aprobadas import aprobadas, primera_frase
from team_agent.persistence.db import init_db


# ---------------------------------------------------------------- primera_frase

def test_corta_en_el_final_de_la_primera_frase():
    t = "El oro sube cuando baja el dólar. Eso lleva midiéndose décadas."
    assert primera_frase(t) == "El oro sube cuando baja el dólar."


def test_un_texto_sin_punto_vuelve_entero():
    """Devolver vacío dejaría la tarjeta sin tesis por un detalle de puntuación."""
    t = "Una frase larga sin punto final que igual explica de qué va la cosa"
    assert primera_frase(t) == t


def test_no_corta_en_una_abreviatura(recwarn):
    """Caso real: 'EE. UU.' aparece en el fundamento de una aprobada.

    Cortar en el primer punto daría '...sobre índices de EE.', que no dice nada.
    """
    t = ("Es la estrategia de reversión más documentada sobre índices de "
         "EE. UU.: dentro de una tendencia alcista, el flujo forzado empuja "
         "el precio por debajo de su media. Luego revierte.")
    salida = primera_frase(t)
    assert salida.endswith("por debajo de su media.")
    assert "EE. UU." in salida


def test_no_corta_en_dos_puntos():
    """Caso real: el fundamento suele venir en forma 'etiqueta: desarrollo'.

    Tratar ':' como fin de frase deja la tesis en una promesa sin cumplir
    ('Prima estructural documentada:') en vez de una afirmación evaluable.
    """
    t = ("Prima estructural documentada: la volatilidad realizada del S&P "
         "revierte a la media más rápido de lo que implica la opcionalidad. "
         "Por eso conviene vender la prima.")
    salida = primera_frase(t)
    assert not salida.endswith(":")
    assert salida == ("Prima estructural documentada: la volatilidad realizada "
                       "del S&P revierte a la media más rápido de lo que implica "
                       "la opcionalidad.")


def test_no_corta_a_media_palabra():
    t = "Primera frase. Segunda frase."
    assert primera_frase(t) == "Primera frase."


def test_texto_vacio_o_nulo_da_cadena_vacia():
    assert primera_frase("") == ""
    assert primera_frase(None) == ""


def test_colapsa_los_saltos_de_linea():
    """El rationale viene con saltos; una tarjeta los mostraría como huecos."""
    assert primera_frase("Dos\n  líneas de una frase. Y otra.") == \
        "Dos líneas de una frase."


# --------------------------------------------------------------------- aprobadas

def _experimento(carpeta, equipo, filas):
    """`filas` es una lista de (id, status, rationale_o_None, description_o_None).

    Dos detalles que el esquema real impone y que si se omiten rompen el test
    por motivos que no tienen nada que ver con lo que se quiere probar:

      · `ideas.signature` es NOT NULL.
      · `carga.cargar` busca la idea por **`ideas.strategy_id`**, no por
        `strategies.idea_id`. Sin esa columna la estrategia se carga sin idea y
        todas las pruebas de la tesis fallan sin explicar por qué.

    El caso "solo description" se reproduce como en los datos reales: sin
    `payload`, con el texto en la columna de la fila.
    """
    import pandas as pd

    carpeta.mkdir(parents=True, exist_ok=True)
    conn = init_db(str(carpeta / "experiment.db"))
    conn.execute(
        "INSERT INTO sessions (id, team, session_num, started_at, data_source,"
        " config_sha) VALUES (?,?,?,?,?,?)",
        (f"ses-{equipo}", equipo, 1, "2026-08-01T10:00:00", "dukascopy", "abc"))
    for sid, status, rationale, descripcion in filas:
        conn.execute(
            "INSERT INTO strategies (id, idea_id, team, session_num, name,"
            " symbol, timeframe, status, code_file, created_at, config_sha)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (sid, f"idea-{sid}", equipo, 1, f"nombre de {sid}", "xauusd", "4h",
             status, f"code/{sid}.py", "2026-08-01T10:00:00", "abc"))
        conn.execute(
            "INSERT INTO ideas (id, team, session_num, session_date, title,"
            " description, signature, status, strategy_id, payload)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            (f"idea-{sid}", equipo, 1, "2026-08-01", sid, descripcion,
             f"sig-{sid}", "APPROVED", sid,
             json.dumps({"rationale": rationale}) if rationale else None))
        if status != "ACTIVE":
            continue
        idx = pd.date_range("2018-01-01", periods=8, freq="1D", name="timestamp")
        rel = f"backtests/{sid}/outsample_returns.parquet"
        (carpeta / f"backtests/{sid}").mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"return": [0.01, -0.02, 0.03, -0.01, 0.02, 0.01, -0.01, 0.02]},
                     index=idx).to_parquet(carpeta / rel)
        conn.execute(
            "INSERT INTO backtest_results (id, strategy_id, phase, period_start,"
            " period_end, sharpe, max_dd, total_return, n_trades, returns_file,"
            " config_sha) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (f"b-{sid}", sid, "outsample", "2018-01-01", "2018-01-08",
             1.42, -0.11, 0.34, 57, rel, "abc"))
    conn.commit()
    conn.close()
    (carpeta / "code").mkdir(exist_ok=True)
    for sid, _, _, _ in filas:
        (carpeta / f"code/{sid}.py").write_text("def generate_signals():\n    pass\n",
                                                encoding="utf-8")
    return carpeta


@pytest.fixture
def repo(tmp_path):
    """Dos experimentos: una aprobada con rationale, otra solo con description,
    y una vetada que no debe aparecer."""
    a = _experimento(tmp_path / "exp-a", "kimi", [
        ("OK_kimi", "ACTIVE",
         "El oro sube cuando baja el dólar. Y eso lleva midiéndose décadas.", None),
        ("NO_kimi", "VETOED", "Da igual, está vetada.", None),
    ])
    b = _experimento(tmp_path / "exp-b", "claude-cli", [
        ("OK_claude", "ACTIVE", None,
         "Sin rationale, solo descripción. Segunda frase."),
    ])
    return [a, b]


def test_solo_salen_las_aprobadas(repo):
    ids = [x.id for x in aprobadas(repo)]
    assert sorted(ids) == ["OK_claude", "OK_kimi"]


def test_el_equipo_y_el_nombre_salen_de_la_base(repo):
    x = next(x for x in aprobadas(repo) if x.id == "OK_kimi")
    assert x.equipo == "kimi"
    assert x.nombre == "nombre de OK_kimi"


def test_la_tesis_sale_del_rationale_recortado(repo):
    x = next(x for x in aprobadas(repo) if x.id == "OK_kimi")
    assert x.tesis == "El oro sube cuando baja el dólar."


def test_sin_rationale_la_tesis_cae_a_description(repo):
    """Dos de las 24 reales solo tienen description; sin esto salen sin tesis."""
    x = next(x for x in aprobadas(repo) if x.id == "OK_claude")
    assert x.tesis == "Sin rationale, solo descripción."


def test_las_metricas_son_las_de_fuera_de_muestra(repo):
    x = next(x for x in aprobadas(repo) if x.id == "OK_kimi")
    assert x.sharpe_oos == pytest.approx(1.42)
    assert x.dd_oos == pytest.approx(-0.11)
    assert x.n_trades_oos == 57


def test_la_chispa_lleva_los_puntos_de_la_curva(repo):
    """El fixture tiene 8 barras y el tope son 60, así que `decimar` las
    devuelve todas: por debajo del tope no recorta nada."""
    x = next(x for x in aprobadas(repo) if x.id == "OK_kimi")
    assert len(x.chispa) == 8
    assert set(x.chispa[0]) == {"t", "v"}


def test_la_chispa_respeta_un_tope_pequeno(repo):
    """`decimar` (Task 1) no promete `len(salida) <= puntos`: por cada uno de
    los `tramos = max(1, puntos // 2)` tramos guarda su mínimo y su máximo (2
    valores), y además fuerza siempre los dos extremos de la serie completa.
    La cota real, verificada por lectura de esa función y por barrido
    empírico contra series aleatorias de varios largos (no solo el fixture de
    8 barras de este test), es `2 * tramos + 2`: con `puntos=4`,
    `tramos=2` y el tope real es `6`, no `4`. Este test pide ese tope real, no
    uno inventado — y que por debajo de él siga habiendo decimación real
    (menos de las 8 barras originales del fixture)."""
    tope = 2 * max(1, 4 // 2) + 2  # = 6, para puntos=4
    x = next(x for x in aprobadas(repo, puntos=4) if x.id == "OK_kimi")
    assert 0 < len(x.chispa) <= tope
    assert len(x.chispa) < 8


# No hay test aquí de que chispa y referencia compartan instantes: `repo` no
# tiene datos de mercado detrás de `curva_de_referencia`, así que
# `x.referencia` sale vacía para las dos aprobadas y un
# `if not x.referencia: continue` no llegaba a ejecutar el cuerpo nunca — la
# garantía real (mismo largo, mismas marcas) la cubre
# `tests/analysis/test_series.py::test_serie_en_conserva_largo_e_instantes_si_la_cubre`
# y sus vecinos, contra `serie_en` directamente y sin necesitar mercado.


def test_se_ordenan_por_sharpe_de_mayor_a_menor(repo):
    ordenadas = aprobadas(repo)
    sharpes = [x.sharpe_oos for x in ordenadas if x.sharpe_oos is not None]
    assert sharpes == sorted(sharpes, reverse=True)


def test_un_experimento_sin_base_no_revienta(tmp_path, repo):
    assert len(aprobadas(list(repo) + [tmp_path / "no-existe"])) == 2
