import os
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

# Intentar importar Prophet; si no está disponible, usar modelo baseline interno
try:
    from prophet import Prophet
    PROPHET_DISPONIBLE = True
except ImportError:
    PROPHET_DISPONIBLE = False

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

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "datos"

# ==============================================================================
# FUNCIONES AUXILIARES (APORTES PROPIOS: VALIDACIÓN, PRONÓSTICO Y MOTOR)
# ==============================================================================
def generar_datos_demo(dias: int = 120) -> pd.DataFrame:
    """Genera datos sintéticos de ventas de una panadería para probar la interfaz sin archivos externos."""
    rng = np.random.default_rng(42)
    fechas = pd.date_range(end=pd.Timestamp.today().normalize(), periods=dias, freq="D")
    productos = [
        ("Croissant", 1.50, 0.70, 45),
        ("Baguette", 1.20, 0.50, 60),
        ("Pan Integral", 2.80, 1.30, 30),
        ("Torta de Chocolate", 12.00, 6.00, 10),
    ]
    registros = []
    for fecha in fechas:
        factor_finde = 1.25 if fecha.dayofweek >= 5 else 1.0
        for nombre, precio, costo, base in productos:
            cantidad = max(0, int(rng.normal(base * factor_finde, base * 0.18)))
            registros.append({
                "fecha": fecha,
                "producto": nombre,
                "cantidad": cantidad,
                "precio_unitario": precio,
                "costo_unitario": costo,
            })
    return pd.DataFrame(registros)


def cargar_archivo(archivo_o_ruta) -> pd.DataFrame:
    nombre = archivo_o_ruta.name if hasattr(archivo_o_ruta, "name") else str(archivo_o_ruta)
    if nombre.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(archivo_o_ruta)
    return pd.read_csv(archivo_o_ruta)


def detectar_columna(columnas, candidatos):
    lower_map = {str(c).strip().lower(): c for c in columnas}
    for cand in candidatos:
        for k, original in lower_map.items():
            if cand in k:
                return original
    return None


def validar_y_normalizar(df: pd.DataFrame, col_fecha, col_prod, col_cant, col_precio, col_costo):
    """Aporte 1: Validación de esquema, limpieza de fechas/números y detección de registros inválidos."""
    advertencias = []
    trabajo = pd.DataFrame()
    trabajo["fecha"] = pd.to_datetime(df[col_fecha], errors="coerce")
    trabajo["producto"] = df[col_prod].astype(str).str.strip() if col_prod else "General"
    trabajo["cantidad"] = pd.to_numeric(df[col_cant], errors="coerce")
    trabajo["precio_unitario"] = (
        pd.to_numeric(df[col_precio], errors="coerce").fillna(1.0) if col_precio else 1.0
    )
    trabajo["costo_unitario"] = (
        pd.to_numeric(df[col_costo], errors="coerce").fillna(0.5) if col_costo else 0.5
    )

    nulos_fecha = int(trabajo["fecha"].isna().sum())
    nulos_cant = int(trabajo["cantidad"].isna().sum())
    negativos = int((trabajo["cantidad"] < 0).sum())

    if nulos_fecha > 0:
        advertencias.append(f"Se descartaron {nulos_fecha} filas con fecha inválida.")
    if nulos_cant > 0:
        advertencias.append(f"Se descartaron {nulos_cant} filas con cantidad no numérica o vacía.")
    if negativos > 0:
        advertencias.append(f"Se ajustaron/descartaron {negativos} filas con cantidad negativa.")

    trabajo = trabajo.dropna(subset=["fecha", "cantidad"])
    trabajo = trabajo[trabajo["cantidad"] >= 0].sort_values("fecha")
    return trabajo, advertencias


def pronosticar_serie(serie_diaria: pd.DataFrame, horizonte: int):
    """Genera pronóstico usando Prophet (si está instalado) o promedio móvil semanal."""
    ds_df = serie_diaria.rename(columns={"fecha": "ds", "cantidad": "y"}).copy()
    ds_df = ds_df.groupby("ds", as_index=False)["y"].sum().sort_values("ds")

    if len(ds_df) < 10:
        media = float(ds_df["y"].mean()) if len(ds_df) > 0 else 0.0
        futuras = pd.date_range(ds_df["ds"].max() + pd.Timedelta(days=1), periods=horizonte, freq="D")
        forecast = pd.DataFrame({"ds": futuras, "yhat": [media] * horizonte})
        return ds_df, forecast, "Promedio simple (menos de 10 días históricos)"

    if PROPHET_DISPONIBLE:
        modelo = Prophet(daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=len(ds_df) >= 365)
        modelo.fit(ds_df)
        futuro = modelo.make_future_dataframe(periods=horizonte, freq="D")
        pred = modelo.predict(futuro)
        pred["yhat"] = pred["yhat"].clip(lower=0)
        return ds_df, pred[["ds", "yhat", "yhat_lower", "yhat_upper"]], "Prophet"
    else:
        ds_df["dow"] = ds_df["ds"].dt.dayofweek
        perfil_semanal = ds_df.groupby("dow")["y"].mean().to_dict()
        media_global = float(ds_df["y"].mean())
        futuras = pd.date_range(ds_df["ds"].max() + pd.Timedelta(days=1), periods=horizonte, freq="D")
        yhat = [max(0.0, perfil_semanal.get(d.dayofweek, media_global)) for d in futuras]
        forecast = pd.DataFrame({"ds": futuras, "yhat": yhat})
        return ds_df, forecast, "Baseline semanal (Prophet no instalado)"


def calcular_metricas(reales: np.ndarray, predichos: np.ndarray) -> dict:
    mae = float(np.mean(np.abs(reales - predichos)))
    rmse = float(np.sqrt(np.mean((reales - predichos) ** 2)))
    mask = reales > 0
    mape = float(np.mean(np.abs((reales[mask] - predichos[mask]) / reales[mask])) * 100) if np.any(mask) else 0.0
    return {"MAE": mae, "RMSE": rmse, "MAPE (%)": mape}


# ==============================================================================
# BARRA LATERAL: CARGA DE DATOS Y PARÁMETROS
# ==============================================================================
with st.sidebar:
    st.header("1. Datos de entrada")
    opciones_origen = ["Datos de demostración", "Subir CSV / Excel"]
    archivos_locales = sorted([p for p in DATA_DIR.glob("*.*") if p.suffix.lower() in {".csv", ".xlsx", ".xls"}]) if DATA_DIR.exists() else []
    if archivos_locales:
        opciones_origen.insert(0, "Archivos locales (datos/)")

    origen = st.radio("Origen de datos", opciones_origen)
    df_crudo = None

    if origen == "Archivos locales (datos/)":
        sel = st.selectbox("Selecciona un archivo", archivos_locales, format_func=lambda p: p.name)
        df_crudo = cargar_archivo(sel)
    elif origen == "Subir CSV / Excel":
        subido = st.file_uploader("Cargar archivo (.csv, .xlsx)", type=["csv", "xlsx", "xls"])
        if subido is not None:
            df_crudo = cargar_archivo(subido)
    else:
        df_crudo = generar_datos_demo()

    st.divider()
    st.header("2. Parámetros de predicción")
    horizonte = st.slider("Horizonte de predicción (días)", min_value=7, max_value=90, value=30)
    dias_validacion = st.slider("Días reservados para validación", min_value=5, max_value=30, value=14)

    st.divider()
    st.header("3. Inventario y simulación")
    inventario_disp = st.number_input("Inventario actual disponible (unidades)", min_value=0.0, value=100.0, step=5.0)
    produccion_plan = st.number_input("Producción / compra planificada (unidades)", min_value=0.0, value=50.0, step=5.0)
    dias_caducidad = st.number_input("Días hasta caducidad del lote", min_value=1, max_value=90, value=3)
    descuento_pct = st.slider("Descuento simulado para excedente (%)", min_value=0, max_value=70, value=30)
    elasticidad = st.slider("Recuperación estimada por descuento (%)", min_value=10, max_value=100, value=60)

# ==============================================================================
# CUERPO PRINCIPAL
# ==============================================================================
if df_crudo is None:
    st.info("Carga un archivo CSV o Excel desde la barra lateral para comenzar.")
    st.stop()

cols = list(df_crudo.columns)
with st.expander("Mapeo y validación de columnas", expanded=False):
    c1, c2, c3, c4, c5 = st.columns(5)
    col_fecha = c1.selectbox("Fecha", cols, index=cols.index(detectar_columna(cols, ["fecha", "date", "ds"]) or cols[0]))
    col_prod = c2.selectbox("Producto (opcional)", ["(Ninguno)"] + cols, index=(cols.index(detectar_columna(cols, ["producto", "article", "item", "product"])) + 1) if detectar_columna(cols, ["producto", "article", "item", "product"]) else 0)
    col_cant = c3.selectbox("Cantidad vendida", cols, index=cols.index(detectar_columna(cols, ["cantidad", "qty", "quantity", "ventas", "sales"]) or cols[0]))
    col_precio = c4.selectbox("Precio unitario (opcional)", ["(Por defecto $1.00)"] + cols, index=(cols.index(detectar_columna(cols, ["precio", "price", "unit_price"])) + 1) if detectar_columna(cols, ["precio", "price", "unit_price"]) else 0)
    col_costo = c5.selectbox("Costo unitario (opcional)", ["(Por defecto $0.50)"] + cols, index=(cols.index(detectar_columna(cols, ["costo", "cost"])) + 1) if detectar_columna(cols, ["costo", "cost"]) else 0)

df_limpio, advertencias = validar_y_normalizar(
    df_crudo,
    col_fecha,
    None if col_prod == "(Ninguno)" else col_prod,
    col_cant,
    None if col_precio == "(Por defecto $1.00)" else col_precio,
    None if col_costo == "(Por defecto $0.50)" else col_costo,
)

for adv in advertencias:
    st.warning(adv)

productos_unicos = sorted(df_limpio["producto"].unique())
producto_sel = st.selectbox("Producto a analizar", ["Todos los productos"] + productos_unicos)

if producto_sel == "Todos los productos":
    df_filtrado = df_limpio.copy()
else:
    df_filtrado = df_limpio[df_limpio["producto"] == producto_sel].copy()

precio_prom = float(df_filtrado["precio_unitario"].mean()) if not df_filtrado.empty else 1.0
costo_prom = float(df_filtrado["costo_unitario"].mean()) if not df_filtrado.empty else 0.5

serie_diaria = df_filtrado.groupby("fecha", as_index=False)["cantidad"].sum().sort_values("fecha")

# Ejecutar pronóstico principal
hist_df, forecast_df, motor_usado = pronosticar_serie(serie_diaria, horizonte)
futuro_solo = forecast_df[forecast_df["ds"] > hist_df["ds"].max()].head(horizonte)

demanda_periodo = float(futuro_solo["yhat"].sum())
demanda_caducidad = float(futuro_solo.head(int(dias_caducidad))["yhat"].sum())
oferta_total = inventario_disp + produccion_plan
excedente_est = max(0.0, oferta_total - demanda_caducidad)
perdida_est = excedente_est * costo_prom
recomendacion_compra = max(0.0, demanda_caducidad - inventario_disp)

# Simulación de descuentos
unidades_recuperadas = excedente_est * (elasticidad / 100.0)
precio_desc = precio_prom * (1 - descuento_pct / 100.0)
ingreso_recuperado = unidades_recuperadas * precio_desc
excedente_final = max(0.0, excedente_est - unidades_recuperadas)

# Alertas
if excedente_est == 0:
    nivel_alerta = "Bajo"
elif excedente_est <= 0.15 * oferta_total:
    nivel_alerta = "Moderado"
else:
    nivel_alerta = "Alto"

# ==============================================================================
# PESTAÑAS DE LA INTERFAZ
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Resumen y Alertas",
    "📈 Predicción de Demanda",
    "💰 Simulador de Descuentos y Donación",
    "🧾 Datos y Exportación",
])

with tab1:
    st.subheader(f"Diagnóstico operativo — {producto_sel}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Demanda prevista (ventana caducidad)", f"{demanda_caducidad:,.1f} u")
    m2.metric("Excedente estimado", f"{excedente_est:,.1f} u")
    m3.metric("Pérdida económica potencial", f"${perdida_est:,.2f}")
    m4.metric("Compra / producción recomendada", f"{recomendacion_compra:,.1f} u")

    st.caption(f"Motor de pronóstico activo: **{motor_usado}**")

    if nivel_alerta == "Alto":
        st.error(
            f"🚨 **Riesgo de desperdicio ALTO**: se proyectan **{excedente_est:,.1f} unidades** sin vender "
            f"antes de {dias_caducidad} día(s). Reduce la producción planificada o activa un descuento."
        )
    elif nivel_alerta == "Moderado":
        st.warning(
            f"⚠️ **Riesgo de desperdicio MODERADO**: posible excedente de **{excedente_est:,.1f} unidades** "
            f"(${perdida_est:,.2f} en costo). Monitorea el inventario."
        )
    else:
        st.success(
            "✅ **Riesgo de desperdicio BAJO**: la oferta disponible se alinea con la demanda proyectada."
        )

    # Validación contra periodo reservado (holdout)
    st.markdown("### Evaluación del modelo (validación temporal)")
    if len(serie_diaria) > dias_validacion + 10:
        train_df = serie_diaria.iloc[:-dias_validacion]
        test_df = serie_diaria.iloc[-dias_validacion:]
        _, fc_val, _ = pronosticar_serie(train_df, dias_validacion)
        pred_val = fc_val[fc_val["ds"] > train_df["fecha"].max()].head(dias_validacion)["yhat"].to_numpy()
        reales_val = test_df["cantidad"].to_numpy()
        n = min(len(reales_val), len(pred_val))
        metricas = calcular_metricas(reales_val[:n], pred_val[:n])
        v1, v2, v3 = st.columns(3)
        v1.metric("MAE", f"{metricas['MAE']:.2f}")
        v2.metric("RMSE", f"{metricas['RMSE']:.2f}")
        v3.metric("MAPE (%)", f"{metricas['MAPE (%)']:.2f}%")
    else:
        st.info("Se necesitan más días históricos para ejecutar la validación temporal.")

with tab2:
    st.subheader(f"Histórico y pronóstico a {horizonte} días")
    hist_plot = hist_df.set_index("ds")[["y"]].rename(columns={"y": "Ventas reales"})
    fc_plot = futuro_solo.set_index("ds")[["yhat"]].rename(columns={"yhat": "Demanda prevista"})
    combinado = pd.concat([hist_plot, fc_plot], axis=0)
    st.line_chart(combinado, use_container_width=True)

    st.markdown("### Tabla de predicciones")
    tabla_pred = futuro_solo.rename(columns={"ds": "Fecha", "yhat": "Demanda estimada"}).copy()
    tabla_pred["Fecha"] = pd.to_datetime(tabla_pred["Fecha"]).dt.strftime("%Y-%m-%d")
    tabla_pred["Demanda estimada"] = tabla_pred["Demanda estimada"].round(2)
    st.dataframe(tabla_pred, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Simulación de descuentos y canal de donación")
    s1, s2, s3 = st.columns(3)
    s1.metric("Precio con descuento", f"${precio_desc:,.2f}", delta=f"-{descuento_pct}%")
    s2.metric("Unidades recuperables por venta", f"{unidades_recuperadas:,.1f} u")
    s3.metric("Ingreso recuperado estimado", f"${ingreso_recuperado:,.2f}")

    if excedente_final > 0:
        st.info(
            f"🤝 **Candidato a donación**: tras el descuento simulado, quedarían aproximadamente "
            f"**{excedente_final:,.1f} unidades** sin vender. Pueden destinarse a bancos de alimentos "
            "o comedores comunitarios, **previa verificación de inocuidad y seguridad alimentaria**."
        )
    else:
        st.success("Con el descuento simulado, el excedente proyectado se absorbería por completo.")

with tab4:
    st.subheader("Vista previa de datos procesados")
    st.dataframe(df_filtrado.head(50), use_container_width=True, hide_index=True)

    reporte = pd.DataFrame([
        {
            "Producto": producto_sel,
            "Motor": motor_usado,
            "Horizonte_dias": horizonte,
            "Ventana_caducidad_dias": dias_caducidad,
            "Demanda_prevista_caducidad": round(demanda_caducidad, 2),
            "Inventario_disponible": inventario_disp,
            "Produccion_planificada": produccion_plan,
            "Excedente_estimado": round(excedente_est, 2),
            "Perdida_estimada_USD": round(perdida_est, 2),
            "Compra_recomendada": round(recomendacion_compra, 2),
            "Nivel_alerta": nivel_alerta,
            "Descuento_simulado_pct": descuento_pct,
            "Ingreso_recuperado_USD": round(ingreso_recuperado, 2),
            "Unidades_donables_est": round(excedente_final, 2),
        }
    ])
    st.download_button(
        label="⬇️ Descargar reporte de recomendaciones (CSV)",
        data=reporte.to_csv(index=False).encode("utf-8"),
        file_name="zerowaste_ai_reporte.csv",
        mime="text/csv",
    )
