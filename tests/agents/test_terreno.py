"""El mapa de terreno: recuentos agregados de lo que el equipo ya envió.

Es la única señal DIRIGIDA que cruza la frontera de decisions/0049, y cruza
como extensión explícita de 0056: recuentos, nunca métricas del tramo de
evaluación ni nombres de aprobadas (decisions/0148).
"""
from __future__ import annotations

import re
import sqlite3

import pytest

from team_agent.agents.terreno import (
    FAMILIAS, TIMEFRAMES, Celda, MapaTerreno, cobertura_por_ambito,
    describir_terreno, familia_de, fundir, instrumento_agregado,
    mapa_de_terreno)
from team_agent.config.universe import BY_SYMBOL
from team_agent.persistence.db import apply_schema


def _base() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    apply_schema(conn)
    return conn


def _estrategia(conn, strategy_id, *, team="claude-cli", session_num=1, symbol="xauusd",
                timeframe="4h", status="VETOED", param_space="{}", con_validacion=False):
    """Una fila de `strategies` con lo mínimo que el mapa mira."""
    conn.execute(
        "INSERT OR REPLACE INTO strategies (id, idea_id, team, session_num, name, symbol,"
        " timeframe, status, code_file, param_space, best_params, created_at, config_sha)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (strategy_id, "i", team, session_num, "n", symbol, timeframe, status, "f.py",
         param_space, "{}", "2026-01-01", "sha"))
    if con_validacion:
        # config_sha es NOT NULL en el esquema real; el brief original lo
        # omitía y el INSERT violaba la restricción.
        conn.execute(
            "INSERT INTO validation_reports (id, strategy_id, created_at, config_sha)"
            " VALUES (?,?,?,?)",
            (f"v_{strategy_id}", strategy_id, "2026-01-01", "sha"))
    conn.commit()


def _celda(mapa, familia, timeframe, instrumento) -> Celda | None:
    for c in mapa.celdas:
        if (c.familia, c.timeframe, c.instrumento) == (familia, timeframe, instrumento):
            return c
    return None


class TestFamilias:
    @pytest.mark.parametrize("prefijo, familia", [
        ("PAIR", "pares"), ("SPRE", "pares"), ("STAT", "pares"),
        ("MEAN", "reversion"), ("REVE", "reversion"),
        ("TREN", "tendencia"), ("MOME", "tendencia"),
        ("BREA", "ruptura"), ("VOLA", "volatilidad"),
        ("INTR", "intradia"), ("GAP", "intradia"),
        ("CALE", "calendario"), ("SEAS", "calendario"),
        ("OVER", "primas"), ("CARR", "primas"),
        ("LIQU", "liquidez"),
        ("PARE", "pares"), ("VALO", "pares"),
    ])
    def test_los_prefijos_conocidos_caen_en_su_familia(self, prefijo, familia):
        assert familia_de(prefijo) == familia

    def test_un_prefijo_desconocido_cae_en_otros(self):
        """El prefijo lo genera el modelo: la tabla nunca va a estar completa."""
        assert familia_de("ZZZZ") == "otros"
        assert familia_de("") == "otros"


class TestInstrumentoAgregado:
    def test_un_instrumento_suelto_es_el_simbolo(self):
        assert instrumento_agregado("XAUUSD") == "xauusd"

    def test_un_par_se_agrega_por_clase_de_activo(self):
        """Hay cientos de pares posibles: sin agregar, ninguna celda junta
        envíos suficientes para decir nada."""
        assert instrumento_agregado("gbpusd-eurusd") == "par:fx/fx"
        assert instrumento_agregado("sp500-eurusd") == "par:fx/idx"
        assert instrumento_agregado("eurusd-sp500") == "par:fx/idx", "el orden no crea celdas distintas"

    def test_un_par_con_un_simbolo_fuera_del_universo(self):
        assert instrumento_agregado("eurusd-zzzusd") == "par:fx/otro"

    def test_las_clases_de_la_ampliacion_tienen_su_codigo(self):
        """Acciones de EE. UU. y criptomonedas entraron con decisions/0131: sin
        código propio, todos sus pares caerían en "otro" y se mezclarían."""
        assert instrumento_agregado("btcusd-ethusd") == "par:cri/cri"
        assert instrumento_agregado("nvda-qqq") == "par:acc/acc"
        assert instrumento_agregado("eurusd-btcusd") == "par:cri/fx"


class TestMapaDeTerreno:
    def test_cuenta_envios_y_aprobadas_por_celda(self):
        conn = _base()
        _estrategia(conn, "TREN_xauusd_4h_a1", status="ACTIVE")
        _estrategia(conn, "TREN_xauusd_4h_a2", status="DORMANT")
        _estrategia(conn, "TREN_xauusd_4h_a3", status="VETOED")
        mapa = mapa_de_terreno(conn, "claude-cli", hasta_sesion=9)
        c = _celda(mapa, "tendencia", "4h", "xauusd")
        assert c.envios == 3
        assert c.aprobadas == 2, "DORMANT también fue aprobada en su día"

    def test_las_cuatro_etapas(self):
        """aprobada / evaluación / optimizador / coder, en ese orden de prioridad."""
        conn = _base()
        # El id sugiere eurusd/1h, pero symbol/timeframe son columnas propias:
        # el brief original no los pasaba y el caso caía en xauusd/4h.
        _estrategia(conn, "MEAN_eurusd_1h_ok", status="ACTIVE", symbol="eurusd", timeframe="1h",
                    param_space='{"p": [1, 2]}', con_validacion=True)
        _estrategia(conn, "MEAN_eurusd_1h_ev", symbol="eurusd", timeframe="1h",
                    param_space='{"p": [1, 2]}', con_validacion=True)
        _estrategia(conn, "MEAN_eurusd_1h_op", symbol="eurusd", timeframe="1h",
                    param_space='{"p": [1, 2]}')
        _estrategia(conn, "MEAN_eurusd_1h_c1", symbol="eurusd", timeframe="1h", param_space="{}")
        _estrategia(conn, "MEAN_eurusd_1h_c2", symbol="eurusd", timeframe="1h", param_space="")
        mapa = mapa_de_terreno(conn, "claude-cli", hasta_sesion=9)
        c = _celda(mapa, "reversion", "1h", "eurusd")
        assert (c.envios, c.aprobadas, c.evaluacion, c.optimizador, c.coder) == (5, 1, 1, 1, 2)

    def test_param_space_nulo_cuenta_como_coder(self):
        conn = _base()
        conn.execute(
            "INSERT INTO strategies (id, idea_id, team, session_num, name, symbol, timeframe,"
            " status, code_file, param_space, created_at, config_sha)"
            " VALUES ('VOLA_ndx_2h_x','i','claude-cli',1,'n','ndx','2h','VETOED','f.py',NULL,"
            "'2026-01-01','sha')")
        conn.commit()
        c = _celda(mapa_de_terreno(conn, "claude-cli", hasta_sesion=9), "volatilidad", "2h", "ndx")
        assert c.coder == 1 and c.optimizador == 0

    def test_hasta_sesion_excluye_la_sesion_en_curso(self):
        """El mapa que ve la sesión N no puede contener lo que N está enviando:
        se calcula una vez, al principio, con `hasta_sesion = N - 1`."""
        conn = _base()
        _estrategia(conn, "TREN_xauusd_4h_v", session_num=5)
        _estrategia(conn, "TREN_xauusd_4h_n", session_num=6)
        mapa = mapa_de_terreno(conn, "claude-cli", hasta_sesion=5)
        assert _celda(mapa, "tendencia", "4h", "xauusd").envios == 1
        assert mapa.hasta_sesion == 5

    def test_otro_equipo_no_entra(self):
        conn = _base()
        _estrategia(conn, "TREN_xauusd_4h_a", team="claude-cli")
        _estrategia(conn, "TREN_xauusd_4h_b", team="claude-mesa")
        mapa = mapa_de_terreno(conn, "claude-mesa", hasta_sesion=9)
        assert _celda(mapa, "tendencia", "4h", "xauusd").envios == 1
        assert mapa.team == "claude-mesa"

    def test_los_ids_anomalos_quedan_fuera(self):
        """`type='gap_'` produce GAP__symbol_tf_hash y `_symbol_tf` devuelve
        symbol='' y timeframe=<símbolo> (15 filas en el control)."""
        conn = _base()
        conn.execute(
            "INSERT INTO strategies (id, idea_id, team, session_num, name, symbol, timeframe,"
            " status, code_file, param_space, created_at, config_sha)"
            " VALUES ('GAP__xauusd_4h_z','i','claude-cli',1,'n','','xauusd','VETOED','f.py','{}',"
            "'2026-01-01','sha')")
        conn.commit()
        mapa = mapa_de_terreno(conn, "claude-cli", hasta_sesion=9)
        assert mapa.celdas == ()

    def test_una_base_vacia_da_un_mapa_vacio(self):
        assert mapa_de_terreno(_base(), "claude-cli", hasta_sesion=9).celdas == ()

    def test_los_pares_se_agregan_en_una_sola_celda(self):
        conn = _base()
        _estrategia(conn, "PAIR_gbpusd-eurusd_4h_a", symbol="gbpusd-eurusd")
        _estrategia(conn, "PAIR_audusd-nzdusd_4h_b", symbol="audusd-nzdusd")
        mapa = mapa_de_terreno(conn, "claude-cli", hasta_sesion=9)
        assert _celda(mapa, "pares", "4h", "par:fx/fx").envios == 2


class TestFundir:
    def test_suma_las_celdas_que_coinciden_y_conserva_las_que_no(self):
        a = MapaTerreno("claude-cli", 200, (
            Celda("tendencia", "4h", "xauusd", 10, 2, 3, 4, 1),
            Celda("pares", "2h", "par:fx/fx", 5, 0, 1, 2, 2)))
        b = MapaTerreno("claude-mesa", 6, (
            Celda("tendencia", "4h", "xauusd", 4, 1, 1, 1, 1),))
        m = fundir(a, b)
        assert _celda(m, "tendencia", "4h", "xauusd") == Celda(
            "tendencia", "4h", "xauusd", 14, 3, 4, 5, 2)
        assert _celda(m, "pares", "2h", "par:fx/fx").envios == 5
        assert m.team == "claude-cli+claude-mesa"
        assert m.hasta_sesion == 200

    def test_fundir_sin_mapas_da_uno_vacio(self):
        assert fundir().celdas == ()


class TestCoberturaPorAmbito:
    def test_cuenta_envios_por_symbol_y_timeframe_desde_una_sesion(self):
        conn = _base()
        _estrategia(conn, "TREN_xauusd_4h_a", session_num=100)
        _estrategia(conn, "MEAN_xauusd_4h_b", session_num=101)
        # El id sugiere eurusd/1h, pero symbol/timeframe son columnas propias:
        # el brief original no los pasaba y el caso quedaba en xauusd/4h.
        _estrategia(conn, "TREN_eurusd_1h_c", session_num=101, symbol="eurusd", timeframe="1h")
        _estrategia(conn, "TREN_xauusd_4h_viejo", session_num=50)
        tabla = cobertura_por_ambito(conn, "claude-cli", desde_sesion=100)
        assert tabla == {("xauusd", "4h"): 2, ("eurusd", "1h"): 1}

    def test_un_ambito_sin_envios_no_aparece(self):
        assert cobertura_por_ambito(_base(), "claude-cli", desde_sesion=1) == {}


def _mapa_rico() -> MapaTerreno:
    return MapaTerreno("claude-cli", 279, (
        Celda("tendencia", "4h", "xauusd", 112, 34, 9, 45, 24),
        Celda("pares", "2h", "par:fx/fx", 484, 9, 24, 218, 233),
        Celda("tendencia", "2h", "ndx", 40, 3, 4, 20, 13),
        Celda("primas", "4h", "sp500", 12, 1, 1, 6, 4),
        Celda("volatilidad", "30min", "gdaxi", 3, 0, 1, 1, 1),
    ))


class TestDescribirTerreno:
    def test_un_mapa_vacio_no_produce_bloque(self):
        """Sin datos no hay nada que decir, y un encabezado solo confundiría."""
        assert describir_terreno(MapaTerreno("claude-mesa", 0, ())) == ""

    def test_lleva_las_tres_capas_y_el_cierre(self):
        t = describir_terreno(_mapa_rico())
        assert t.startswith("MAPA DEL TERRENO")
        assert "hasta la sesión 279" in t
        assert "Por familia y timeframe" in t
        assert "Celdas más probadas" in t
        assert "Poco o nada explorado" in t
        assert t.rstrip().endswith("sin explorar es una apuesta con información cero.")

    def test_la_capa_de_familias_agrega_los_timeframes(self):
        t = describir_terreno(_mapa_rico())
        fila = next(l for l in t.splitlines() if l.strip().startswith("tendencia"))
        assert "4h 112→34" in fila and "2h 40→3" in fila
        assert "15min —" in fila, "un timeframe sin envíos se marca, no se omite"

    def test_la_capa_de_celdas_lleva_el_reparto_de_muertes_en_enteros(self):
        t = describir_terreno(_mapa_rico())
        fila = next(l for l in t.splitlines() if "par:fx/fx" in l)
        assert "484→9" in fila
        assert "coder 5" in fila and "optimizador 45" in fila and "evaluación 48" in fila

    def test_las_celdas_flojas_no_ocupan_una_linea_propia(self):
        """Con menos de MIN_ENVIOS_CELDA envíos la tasa de la celda es ruido."""
        t = describir_terreno(_mapa_rico())
        cuerpo = t.split("Poco o nada explorado")[0]
        assert "gdaxi" not in cuerpo

    def test_se_respeta_el_tope_de_celdas(self):
        celdas = tuple(Celda("tendencia", "4h", f"i{i}", 100 - i, 1, 1, 1, 97 - i)
                       for i in range(50))
        t = describir_terreno(MapaTerreno("claude-cli", 9, celdas), max_celdas=20)
        # El split cae en medio del encabezado de la capa ("Celdas más
        # probadas — envíos→aprobadas..."); se descarta el resto de esa
        # línea antes de contar, o el remanente del encabezado colaría como
        # una línea más.
        resto = t.split("Celdas más probadas")[1].split("\n", 1)[1]
        bloque = resto.split("Poco o nada explorado")[0]
        assert len([l for l in bloque.splitlines() if l.strip()]) == 20

    def test_ordena_las_celdas_aunque_el_mapa_venga_desordenado(self):
        """El tope toma las más probadas aunque quien arme el mapa no lo haya
        ordenado: por envíos descendente y, en empate, familia, timeframe e
        instrumento."""
        celdas = (
            Celda("tendencia", "4h", "ndx", 6, 0, 1, 1, 4),
            Celda("reversion", "1h", "xauusd", 30, 2, 1, 5, 22),
            Celda("tendencia", "1h", "sp500", 12, 1, 1, 5, 5),
            Celda("breakout", "1h", "gdaxi", 12, 0, 2, 5, 5),
        )
        t = describir_terreno(MapaTerreno("claude-cli", 9, celdas), max_celdas=3,
                              min_envios=1)
        resto = t.split("Celdas más probadas")[1].split("\n", 1)[1]
        bloque = resto.split("Poco o nada explorado")[0]
        filas = [l.split()[:3] for l in bloque.splitlines() if l.strip()]
        assert filas == [["reversion", "1h", "xauusd"], ["breakout", "1h", "gdaxi"],
                         ["tendencia", "1h", "sp500"]]

    def test_lista_lo_poco_explorado_y_las_familias_sin_probar(self):
        t = describir_terreno(_mapa_rico())
        cola = t.split("Poco o nada explorado")[1]
        assert "15min:" in cola, "ningún instrumento tiene envíos en 15min"
        assert "familias sin probar:" in cola
        assert "liquidez" not in cola, "una familia ausente del mapa no se inventa"

    def test_h8_ordena_por_envios_ascendente_no_alfabetico(self):
        """H8: dentro de un timeframe, los instrumentos con menos envíos van
        primero (empate estable por nombre), no el orden alfabético plano.

        Se satura el resto del universo con envíos por encima del umbral para
        que los dos únicos candidatos sean "audusd" (4 envíos) y "xrpusd" (1
        envío): alfabéticamente "audusd" va primero, pero por H8 debe ir
        después por tener más envíos.
        """
        saturados = tuple(
            Celda("tendencia", "4h", s, 100, 0, 50, 30, 20)
            for s in BY_SYMBOL if s not in ("audusd", "xrpusd"))
        celdas = saturados + (
            Celda("tendencia", "4h", "audusd", 4, 0, 1, 1, 2),
            Celda("tendencia", "4h", "xrpusd", 1, 0, 1, 0, 0),
        )
        t = describir_terreno(
            MapaTerreno("claude-cli", 9, celdas), umbral_sin_explorar=4)
        cola = t.split("Poco o nada explorado")[1]
        fila_4h = next(l for l in cola.splitlines() if l.strip().startswith("4h:"))
        assert "audusd" in fila_4h and "xrpusd" in fila_4h
        assert fila_4h.index("xrpusd") < fila_4h.index("audusd"), (
            "xrpusd tiene menos envíos (1) que audusd (4): debe ir primero "
            "aunque el orden alfabético lo pondría después")

    def test_cabe_en_unas_cuarenta_lineas(self):
        """Va dentro de un prompt que ya es largo: si crece, deja de leerse."""
        celdas = tuple(Celda(f, tf, f"i{i}", 100 - i, 2, 10, 40, 48 - i)
                       for i, (f, tf) in enumerate(
                           [(f, tf) for f in FAMILIAS for tf in TIMEFRAMES]))
        t = describir_terreno(MapaTerreno("claude-cli", 9, celdas))
        assert len(t.splitlines()) <= 48


class TestElTerrenoNoFiltraNadaDelTramoDeEvaluacion:
    """Las guardas que hacen legítimo este canal (decisions/0049, 0148)."""

    def test_ni_un_solo_decimal(self):
        """Un decimal sería un canal por el que colar una métrica. Solo enteros."""
        t = describir_terreno(_mapa_rico())
        assert re.search(r"\d\.\d", t) is None, t

    def test_no_dice_tramo_de_evaluacion(self):
        """Está en PALABRAS_PROHIBIDAS de la mesa; la etapa se llama 'evaluación'."""
        t = describir_terreno(_mapa_rico()).lower()
        assert "tramo de evaluación" not in t
        for palabra in ("outsample", "fuera de muestra", "dsr", "deflated", "monkey"):
            assert palabra not in t

    def test_no_nombra_ninguna_estrategia(self):
        """Solo hay familias, timeframes e instrumentos: no hay de dónde salga
        el nombre de una aprobada."""
        t = describir_terreno(_mapa_rico())
        assert "NOMBRE" not in t.upper().replace("MAPA DEL TERRENO", "")


import threading

from team_agent.agents.terreno import terreno_de_la_sesion


class _Store:
    def __init__(self, conn):
        self.conn = conn
        self._lock = threading.Lock()


class TestTerrenoDeLaSesion:
    """Se calcula UNA vez, al principio de la sesión, con `hasta_sesion = N - 1`
    (decisions/0148)."""

    def test_un_brazo_que_no_lo_ve_ni_lo_calcula(self, monkeypatch):
        conn = _base()
        _estrategia(conn, "TREN_xauusd_4h_a", session_num=3)

        def revienta(*a, **k):
            raise AssertionError("un brazo que no ve el terreno no consulta la base")

        monkeypatch.setattr("team_agent.agents.terreno.mapa_de_terreno", revienta)
        base = MapaTerreno("claude-cli", 233, (Celda("tendencia", "4h", "xauusd", 10, 2, 3, 4, 1),))
        for modo in ("completa", "sin_memoria", "solo_vetos", "curada_por_el_modelo"):
            assert terreno_de_la_sesion(_Store(conn), "claude-cli", 5, modo) == (None, None)
            assert terreno_de_la_sesion(_Store(conn), "claude-cli", 5, modo,
                                        base=base) == (None, None)

    def test_v2_excluye_la_sesion_en_curso(self):
        conn = _base()
        _estrategia(conn, "TREN_xauusd_4h_a", session_num=3)
        _estrategia(conn, "TREN_xauusd_4h_b", session_num=5)
        mapa, texto = terreno_de_la_sesion(_Store(conn), "claude-cli", 5, "v2")
        assert mapa.hasta_sesion == 4
        assert _celda(mapa, "tendencia", "4h", "xauusd").envios == 1
        assert texto.startswith("MAPA DEL TERRENO") and "hasta la sesión 4" in texto

    def test_la_consulta_va_bajo_el_candado_del_store(self, monkeypatch):
        """La conexión es la misma que después comparten los hilos de la sesión."""
        store = _Store(_base())
        visto = {}
        real = mapa_de_terreno

        def espia(conn, team, hasta_sesion):
            visto["bloqueado"] = store._lock.locked()
            return real(conn, team, hasta_sesion)

        monkeypatch.setattr("team_agent.agents.terreno.mapa_de_terreno", espia)
        terreno_de_la_sesion(store, "claude-cli", 5, "v2")
        assert visto == {"bloqueado": True}

    def test_sin_store_y_sin_base_no_hay_mapa(self):
        assert terreno_de_la_sesion(None, "claude-cli", 5, "v2") == (None, None)

    def test_un_mapa_vacio_no_produce_texto(self):
        mapa, texto = terreno_de_la_sesion(_Store(_base()), "claude-cli", 1, "v2")
        assert mapa.celdas == () and texto is None

    def test_la_base_se_funde_con_el_mapa_propio(self):
        """La semilla de la mesa (decisions/0151): su mapa más el del control."""
        conn = _base()
        _estrategia(conn, "TREN_xauusd_4h_a", team="claude-mesa", session_num=1)
        base = MapaTerreno("claude-cli", 233, (Celda("tendencia", "4h", "xauusd", 10, 2, 3, 4, 1),))
        mapa, _ = terreno_de_la_sesion(_Store(conn), "claude-mesa", 2, "v2", base=base)
        assert _celda(mapa, "tendencia", "4h", "xauusd").envios == 11
        solo_base, _ = terreno_de_la_sesion(None, "claude-mesa", 2, "solo_terreno", base=base)
        assert solo_base == base

    def test_el_encabezado_de_un_mapa_fundido_no_confunde_las_sesiones(self):
        """H7: S0 es una sesión del control, no de la mesa. Un mapa fundido no
        puede decir "hasta la sesión 233" como si la mesa llevara 233."""
        conn = _base()
        _estrategia(conn, "TREN_xauusd_4h_a", team="claude-mesa", session_num=1)
        base = MapaTerreno("claude-cli", 233, (Celda("tendencia", "4h", "xauusd", 10, 2, 3, 4, 1),))
        _, texto = terreno_de_la_sesion(_Store(conn), "claude-mesa", 3, "v2", base=base)
        cabecera = texto.splitlines()[0]
        assert cabecera.startswith("MAPA DEL TERRENO")
        assert "hasta la sesión 233" not in cabecera
        assert "control hasta su sesión 233" in cabecera
        assert "propias hasta la 2" in cabecera
        _, texto = terreno_de_la_sesion(None, "claude-mesa", 1, "v2", base=base)
        cabecera = texto.splitlines()[0]
        assert "control hasta su sesión 233" in cabecera
        assert "hasta la sesión 233" not in cabecera


class TestUnFalloDelMapaNoTumbaLaSesion:
    """decisions/0073: si la consulta del mapa revienta (base bloqueada,
    esquema cambiado) se registra y la sesión sigue: con la semilla sola si la
    hay, sin mapa si no."""

    @pytest.fixture
    def revienta(self, monkeypatch, caplog):
        import logging

        def _revienta(*a, **k):
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr("team_agent.agents.terreno.mapa_de_terreno", _revienta)
        # `setup_logging` corta la propagación de "team_agent"; caplog escucha
        # en la raíz.
        monkeypatch.setattr(logging.getLogger("team_agent"), "propagate", True)
        caplog.set_level(logging.ERROR, logger="team_agent")
        return caplog

    def test_sin_base_no_hay_mapa_y_queda_registrado(self, revienta):
        store = _Store(_base())
        assert terreno_de_la_sesion(store, "claude-cli", 5, "v2") == (None, None)
        assert "database is locked" in revienta.text
        assert not store._lock.locked(), "el candado se suelta aunque reviente"

    def test_con_base_queda_la_semilla_sola(self, revienta):
        base = MapaTerreno("claude-cli", 233, (Celda("tendencia", "4h", "xauusd", 10, 2, 3, 4, 1),))
        mapa, texto = terreno_de_la_sesion(_Store(_base()), "claude-mesa", 2, "v2", base=base)
        assert mapa == base
        assert texto == describir_terreno(mapa)
        assert "control hasta su sesión 233" in texto.splitlines()[0]
        assert "database is locked" in revienta.text


from team_agent.agents.terreno import celda_de, familia_de_tipo, marginal


class TestBusquedasEnElMapa:
    @pytest.mark.parametrize("tipo, familia", [
        ("mean_reversion", "reversion"), ("gap_fill", "intradia"),
        ("Tendencia", "tendencia"), ("BREAKOUT", "ruptura"), ("zzz", "otros"), ("", "otros"),
    ])
    def test_familia_de_tipo(self, tipo, familia):
        """Misma regla que el prefijo del id (`type[:4].upper()` cortado en el
        primer `_`), y además acepta el nombre de una familia."""
        assert familia_de_tipo(tipo) == familia

    def test_celda_de_y_marginal(self):
        m = _mapa_rico()
        assert celda_de(m, "tendencia", "4h", "xauusd").envios == 112
        assert celda_de(m, "tendencia", "1h", "xauusd") is None
        t4 = marginal(m, "tendencia", "4h")
        assert t4 == Celda("tendencia", "4h", "todos", 112, 34, 9, 45, 24)
        assert marginal(m, "liquidez", "4h") is None
