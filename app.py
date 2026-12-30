import os
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import streamlit as st

# Intentar importar Prophet; si no está disponible, usar Baseline semanal.
try:
    from prophet import Prophet
    PROPHET_DISPONIBLE = True
except ImportError:
    PROPHET_DISPONIBLE = False

# Intentar importar tu módulo asistente_ia.py (requiere motor, simulador, numeros en el repo)
ASISTENTE_EXTERNO = False
try:
    from asistente_ia import (
        crear_asistente,
        consultar_simulacion,
        responder_ia,
        generar_recomendaciones,
    )
    ASISTENTE_EXTERNO = True
except Exception:
    ASISTENTE_EXTERNO = False


# ==============================================================================
# CONFIGURACIÓN DE PÁGINA
# ==============================================================================
st.set_page_config(
    page_title="ZeroWaste AI",
    page_icon="🌱",
    layout="wide",
)

st.title("🌱 ZeroWaste AI")
st.caption(
    "Prevención del desperdicio alimentario y reducción de pérdidas económicas mediante IA | "
    "Equipo: Rafael De La Torre, Justin Rodríguez, Diego Escudero"
)


# ==============================================================================
# FUNCIONES DE UTILIDAD Y PRONÓSTICO
# ==============================================================================
def cargar_archivo(archivo) -> pd.DataFrame:
    nombre = archivo.name.lower()
    if nombre.endswith(".csv"):
        try:
            df = pd.read_csv(archivo, sep=None, engine="python", encoding="utf-8-sig")
        except UnicodeDecodeError:
            archivo.seek(0)
            df = pd.read_csv(archivo, sep=None, engine="python", encoding="latin1")
    else:
        df = pd.read_excel(archivo)
    return df


def normalizar_columnas(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    cols = {str(c).strip().lower(): c for c in df.columns}

    def buscar(candidatos):
        for cand in candidatos:
            for k, orig in cols.items():
                if cand in k:
                    return orig
        return None

    col_fecha = buscar(["fecha", "date", "dia", "ds"])
    col_prod = buscar(["producto", "article", "product", "articulo", "item", "nombre", "descripcion"])
    col_cant = buscar(["cantidad", "quantity", "ventas", "venta", "qty", "y", "unidades"])

    if not col_fecha or not col_prod or not col_cant:
        raise ValueError(
            "El archivo debe tener columnas identificables de Fecha, Producto y Cantidad. "
            f"Detectadas: {list(df.columns)}"
        )

    out = pd.DataFrame({
        "Fecha": pd.to_datetime(df[col_fecha], errors="coerce"),
        "Producto": df[col_prod].astype(str).str.strip(),
        "Cantidad": pd.to_numeric(df[col_cant], errors="coerce"),
    })
    out = out.dropna(subset=["Fecha", "Producto", "Cantidad"])
    out = out[out["Cantidad"] >= 0]
    return out


def pronosticar_demanda(df_prod: pd.DataFrame, horizonte: int = 7) -> dict:
    serie = (
        df_prod.groupby(df_prod["Fecha"].dt.normalize())["Cantidad"]
        .sum()
        .reset_index()
        .sort_values("Fecha")
    )
    serie.columns = ["ds", "y"]

    if len(serie) < 3:
        prom = float(serie["y"].mean()) if len(serie) else 0.0
        ultima = serie["ds"].max() if len(serie) else pd.Timestamp.today().normalize()
        fechas = [ultima + pd.Timedelta(days=i) for i in range(1, horizonte + 1)]
        tabla = pd.DataFrame({
            "Fecha": fechas,
            "Demanda estimada": [round(prom, 1)] * horizonte,
        })
        return {
            "metodo": "Baseline semanal",
            "pronostico": tabla,
            "total": round(float(tabla["Demanda estimada"].sum()), 1),
            "promedio": round(prom, 2),
            "mae": 0.0,
            "dias_evaluados": len(serie),
        }

    if PROPHET_DISPONIBLE and len(serie) >= 14:
        try:
            m = Prophet(daily_seasonality=False, weekly_seasonality=True)
            m.fit(serie)
            futuro = m.make_future_dataframe(periods=horizonte)
            pred = m.predict(futuro)
            fut = pred.tail(horizonte)[["ds", "yhat"]].copy()
            fut["yhat"] = fut["yhat"].clip(lower=0).round(1)
            fut.columns = ["Fecha", "Demanda estimada"]

            # MAE in-sample simple como referencia rápida
            eval_df = pred.iloc[:len(serie)]["yhat"].clip(lower=0).values
            mae = float(np.mean(np.abs(serie["y"].values - eval_df)))
            return {
                "metodo": "Original",
                "pronostico": fut.reset_index(drop=True),
                "total": round(float(fut["Demanda estimada"].sum()), 1),
                "promedio": round(float(fut["Demanda estimada"].mean()), 2),
                "mae": round(mae, 2),
                "dias_evaluados": len(serie),
            }
        except Exception:
            pass

    # Respaldo: Baseline semanal
    serie["dow"] = serie["ds"].dt.dayofweek
    prom_dow = serie.groupby("dow")["y"].mean().to_dict()
    prom_global = float(serie["y"].mean())
    ultima = serie["ds"].max()
    fechas = [ultima + pd.Timedelta(days=i) for i in range(1, horizonte + 1)]
    preds = [round(float(prom_dow.get(f.dayofweek, prom_global)), 1) for f in fechas]
    est_hist = serie["dow"].map(lambda d: prom_dow.get(d, prom_global)).values
    mae = float(np.mean(np.abs(serie["y"].values - est_hist)))
    tabla = pd.DataFrame({"Fecha": fechas, "Demanda estimada": preds})
    return {
        "metodo": "Semanal",
        "pronostico": tabla,
        "total": round(float(tabla["Demanda estimada"].sum()), 1),
        "promedio": round(float(tabla["Demanda estimada"].mean()), 2),
        "mae": round(mae, 2),
        "dias_evaluados": len(serie),
    }


def respuesta_local_respaldo(pregunta: str, ctx: dict) -> str:
    q = (pregunta or "").lower()
    prod = ctx["producto"]
    dem = ctx["demanda"]
    inv = ctx["inventario"]
    exc = ctx["excedente"]
    perd = ctx["perdida"]
    costo = ctx["costo"]
    metodo = ctx["metodo"]
    u = ctx["unidad"]
    accion = ctx["accion"]

    if any(p in q for p in ["prophet", "baseline", "metodo", "método", "modelo"]):
        return (
            f"El motor activo para **{prod}** es **{metodo}** "
            f"({'Prophet instalado' if PROPHET_DISPONIBLE else 'Baseline semanal como respaldo porque Prophet no está instalado en la nube'}). "
            f"Error absoluto medio (MAE): {ctx['mae']:.2f} {u}."
        )
    if any(p in q for p in ["descuento", "donar", "donación", "donacion", "merma", "desperdicio"]):
        if exc > 0:
            return (
                f"Con {inv:.1f} {u} en inventario frente a {dem:.1f} {u} estimados, "
                f"hay un excedente potencial de **{exc:.1f} {u}** (riesgo: **${perd:.2f}**). "
                "Revisa la pestaña **Simulador de Descuentos y Donación** y valida inocuidad antes de donar."
            )
        return (
            f"No se proyecta excedente para **{prod}** (inventario {inv:.1f} {u} vs. demanda {dem:.1f} {u}). "
            f"Se sugiere **{accion} {ctx['compra_rec']:.1f} {u}**."
        )
    if any(p in q for p in ["cuanto", "cuánto", "producir", "comprar", "reponer", "preparar"]):
        return (
            f"Para **{prod}**, la demanda estimada es **{dem:.1f} {u}** y tienes **{inv:.1f} {u}**. "
            f"Recomendación: **{accion} {ctx['compra_rec']:.1f} {u}** (verifica vigencia del stock)."
        )
    return (
        f"Resumen rápido de **{prod}** ({u}): demanda estimada **{dem:.1f}**, "
        f"inventario **{inv:.1f}**, excedente **{exc:.1f}** (riesgo **${perd:.2f}**), "
        f"costo unitario **${costo:.2f}**. Pregúntame por descuentos, donación, "
        f"cantidad a {accion} o el motor de pronóstico."
    )


def datos_demo() -> pd.DataFrame:
    hoy = pd.Timestamp.today().normalize()
    fechas = pd.date_range(end=hoy, periods=28, freq="D")
    rng = np.random.default_rng(42)
    filas = []
    for f in fechas:
        fin_sem = 1.25 if f.dayofweek >= 5 else 1.0
        filas.append({"Fecha": f, "Producto": "Croissant", "Cantidad": int(round(35 * fin_sem + rng.normal(0, 4)))})
        filas.append({"Fecha": f, "Producto": "Muffin de Arándano", "Cantidad": int(round(20 * fin_sem + rng.normal(0, 3)))})
        filas.append({"Fecha": f, "Producto": "Baguette", "Cantidad": int(round(28 * fin_sem + rng.normal(0, 4)))})
    return pd.DataFrame(filas)


# ==============================================================================
# BARRA LATERAL (CONFIGURACIÓN)
# ==============================================================================
with st.sidebar:
    st.header("Configuración")
    archivo = st.file_uploader(
        "Cargar historial de ventas (CSV o Excel)",
        type=["csv", "xlsx", "xls"],
    )

    if archivo is not None:
        try:
            df_raw = cargar_archivo(archivo)
            df = normalizar_columnas(df_raw)
            st.success(f"Archivo cargado: {len(df)} registros")
        except Exception as e:
            st.error(f"Error al leer el archivo: {e}")
            st.stop()
    else:
        st.info("Usando datos de demostración. Sube tu CSV o Excel (ej. `cafeteria.xlsx`) para analizar tus ventas.")
        df = datos_demo()

    negocios = {
        "Panadería": "producir",
        "Cafetería": "preparar",
        "Restaurante": "preparar",
        "Supermercado": "reponer",
        "Tienda comercial": "comprar",
        "Otro": "abastecer",
    }
    tipo_negocio = st.selectbox("Tipo de establecimiento", list(negocios.keys()), index=1)
    accion = negocios[tipo_negocio]

    productos = sorted(df["Producto"].unique().tolist())
    producto = st.selectbox("Producto a analizar", productos)
    unidad = st.selectbox("Unidad de medida", ["unidades", "kg", "L"], index=0)
    horizonte = st.slider("Horizonte de pronóstico (días)", 3, 14, 7)
    inventario = st.number_input(f"Inventario disponible ({unidad})", min_value=0.0, value=40.0, step=1.0)
    costo_unitario = st.number_input(f"Costo por unidad ({unidad}) ($)", min_value=0.0, value=0.50, step=0.05)


# ==============================================================================
# CÁLCULOS PRINCIPALES
# ==============================================================================
df_prod = df[df["Producto"] == producto].copy()
resultado = pronosticar_demanda(df_prod, horizonte=horizonte)
resultado["producto"] = producto
resultado["unidad"] = unidad

demanda_total = float(resultado["total"])
excedente = max(0.0, float(inventario) - demanda_total)
compra_rec = max(0.0, demanda_total - float(inventario))
perdida_potencial = excedente * float(costo_unitario)
motor_label = "Prophet" if resultado["metodo"] == "Original" else "Baseline semanal"

ctx = {
    "producto": producto,
    "unidad": unidad,
    "demanda": demanda_total,
    "inventario": float(inventario),
    "excedente": excedente,
    "compra_rec": compra_rec,
    "perdida": perdida_potencial,
    "costo": float(costo_unitario),
    "metodo": motor_label,
    "mae": float(resultado["mae"]),
    "accion": accion,
}


# ==============================================================================
# PESTAÑAS
# ==============================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Resumen y Alertas",
    "📈 Predicción de Demanda",
    "💰 Simulador de Descuentos y Donación",
    "🧾 Datos y Exportación",
    "🤖 Chatbot",
])

with tab1:
    st.subheader(f"Diagnóstico de riesgo — {producto}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Demanda prevista", f"{demanda_total:.1f} {unidad}")
    c2.metric("Excedente estimado", f"{excedente:.1f} {unidad}")
    c3.metric("Pérdida potencial", f"${perdida_potencial:.2f}")
    c4.metric(f"{accion.capitalize()} recomendada", f"{compra_rec:.1f} {unidad}")

    if excedente > 0:
        st.warning(
            f"⚠️ Riesgo de excedente detectado: {excedente:.1f} {unidad} podrían sobrar "
            f"(costo estimado en riesgo: ${perdida_potencial:.2f}). "
            "Revisa la pestaña de Simulador para evaluar descuentos o donación."
        )
    else:
        st.success(
            f"✅ Riesgo bajo de desperdicio. Tu inventario ({inventario:.1f} {unidad}) "
            f"es cubierto por la demanda prevista ({demanda_total:.1f} {unidad})."
        )

    st.caption(
        f"Motor activo: **{motor_label}** | MAE histórico: **{resultado['mae']:.2f} {unidad}** "
        f"| Días evaluados: **{resultado['dias_evaluados']}**"
    )

with tab2:
    st.subheader(f"Pronóstico diario ({horizonte} días) — {producto}")
    st.line_chart(resultado["pronostico"].set_index("Fecha")["Demanda estimada"])
    st.dataframe(resultado["pronostico"], use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Simulador de Descuentos y Donación")
    desc_pct = st.slider("Descuento promocional (%)", 10, 70, 30, step=5)
    tasa_recup = st.slider("Porcentaje del excedente que esperas vender con descuento (%)", 0, 100, 60, step=5)

    vendido_desc = excedente * (tasa_recup / 100.0)
    donable = max(0.0, excedente - vendido_desc)
    ingreso_recup = vendido_desc * float(costo_unitario) * (1.0 - desc_pct / 100.0)

    s1, s2, s3 = st.columns(3)
    s1.metric("Unidades vendidas con descuento", f"{vendido_desc:.1f} {unidad}")
    s2.metric("Ingreso recuperado estimado", f"${ingreso_recup:.2f}")
    s3.metric("Remanente candidato a donación", f"{donable:.1f} {unidad}")

    st.caption("Verifica siempre la inocuidad y vigencia de los lotes antes de donar alimentos.")

with tab4:
    st.subheader("Datos cargados y exportación")
    st.dataframe(df_prod.sort_values("Fecha", ascending=False), use_container_width=True, hide_index=True)
    csv_bytes = resultado["pronostico"].to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Descargar pronóstico (CSV)",
        data=csv_bytes,
        file_name=f"pronostico_{producto.lower().replace(' ', '_')}.csv",
        mime="text/csv",
    )

with tab5:
    st.subheader("Asistente Gerencial — ZeroWaste Assistant")
    st.caption(
        "Modo conectado: **asistente_ia.py**"
        if ASISTENTE_EXTERNO
        else "Modo integrado activo (puedes subir `motor.py`, `simulador.py` y `numeros.py` junto a `asistente_ia.py` para usar el módulo completo)."
    )

    # Reiniciar historial si cambia el producto analizado
    if st.session_state.get("chat_producto") != producto:
        st.session_state.chat_producto = producto
        st.session_state.chat_mensajes = [
            {
                "role": "assistant",
                "content": (
                    f"Hola, estoy analizando **{producto}** ({tipo_negocio}). "
                    f"Demanda estimada: **{demanda_total:.1f} {unidad}**, inventario: **{inventario:.1f} {unidad}**. "
                    "¿Qué escenario quieres revisar?"
                ),
            }
        ]
        if ASISTENTE_EXTERNO:
            try:
                st.session_state.historial_ia = crear_asistente(resultado, tipo_negocio, accion)
                st.session_state.historial_ia[0]["content"] += (
                    f"\nCosto por unidad: ${costo_unitario}. Inventario inicial: {inventario} {unidad}."
                )
            except Exception:
                st.session_state.historial_ia = []

    for msg in st.session_state.chat_mensajes:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    pregunta = st.chat_input("Ej: ¿Qué pasa si compro 20? / ¿Cómo reduzco el desperdicio?")
    if pregunta:
        st.session_state.chat_mensajes.append({"role": "user", "content": pregunta})
        with st.chat_message("user"):
            st.markdown(pregunta)

        respuesta = None
        if ASISTENTE_EXTERNO:
            try:
                respuesta = consultar_simulacion(
                    pregunta,
                    resultado,
                    costo=costo_unitario,
                    inventario=inventario,
                    accion=accion,
                )
                if respuesta is None:
                    hist = st.session_state.get("historial_ia", [])
                    resp_ollama = responder_ia(pregunta, hist)
                    # Si Ollama no está disponible en la nube, usar respuesta local contextual
                    if "No pude obtener una respuesta de Ollama" in resp_ollama:
                        respuesta = respuesta_local_respaldo(pregunta, ctx)
                    else:
                        respuesta = resp_ollama
            except Exception:
                respuesta = respuesta_local_respaldo(pregunta, ctx)
        else:
            respuesta = respuesta_local_respaldo(pregunta, ctx)

        st.session_state.chat_mensajes.append({"role": "assistant", "content": respuesta})
        with st.chat_message("assistant"):
            st.markdown(respuesta)
