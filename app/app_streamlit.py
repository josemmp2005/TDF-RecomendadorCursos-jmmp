# =============================================================================
# Aplicación Streamlit - Sistema de Recomendación de Cursos
# =============================================================================
# Esta aplicación proporciona una interfaz interactiva para visualizar clusters
# de usuarios y generar recomendaciones personalizadas de cursos.
# =============================================================================

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.recomendador import recomendar_cursos

# Configuración de la página Streamlit
st.set_page_config(page_title="Sistema de Recomendación de Cursos", layout="wide")

# Titulos y descripción de la aplicación
st.title("Sistema de Recomendación de Cursos")
st.write("Aplicación de clustering y filtrado colaborativo para recomendar cursos en una plataforma educativa.")

# Cargar los datos de usuarios clusterizados desde el archivo CSV
tabla = pd.read_csv("data/usuarios_clusterizados.csv")

st.subheader("Vista general de usuarios segmentados")
st.dataframe(tabla)

# Crear selector desplegable para elegir un usuario
usuarios_disponibles = tabla["usuario_id"].tolist()
usuario_objetivo = st.selectbox("Selecciona un usuario", usuarios_disponibles)

# Obtener y mostrar el cluster asignado al usuario seleccionado
cluster_usuario = tabla.loc[tabla["usuario_id"] == usuario_objetivo, "cluster"].values[0]
st.write(f"**Cluster asignado al usuario {usuario_objetivo}:** {cluster_usuario}")

# Botón interactivo para generar recomendaciones personalizadas
if st.button("Generar recomendaciones"):
    # Obtener recomendaciones de cursos y usuarios similares
    recomendaciones, cluster_usuario, usuarios_similares = recomendar_cursos(usuario_objetivo, top_n=5)

    # Mostrar los usuarios del mismo cluster con mayor similitud
    st.subheader("Usuarios más similares")
    st.dataframe(usuarios_similares.reset_index().rename(columns={"index": "usuario_id", usuario_objetivo: "similitud"}))

    # Mostrar los cursos recomendados
    st.subheader("Cursos recomendados")
    if recomendaciones.empty:
        st.warning("No se han encontrado recomendaciones para este usuario.")
    else:
        st.dataframe(recomendaciones)

# =============================================================================
# Visualización de clusters en 2D usando PCA (Análisis de Componentes Principales)
# =============================================================================
st.subheader("Visualización de clusters")

# Características que se utilizan en el modelo de clustering
columnas_modelo = [
    "num_cursos_vistos",
    "num_cursos_completados",
    "progreso_medio",
    "valoracion_media",
    "frecuencia_acceso_semanal",
    "tiempo_medio_sesion",
    "porcentaje_finalizacion"
]

# Obtener las características y normalizar los datos
X = tabla[columnas_modelo]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Reducir dimensionalidad a 2 componentes principales para visualización
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Agregar las componentes principales a la tabla
tabla["pca_1"] = X_pca[:, 0]
tabla["pca_2"] = X_pca[:, 1]

# Crear figura y gráfico de dispersión
fig, ax = plt.subplots(figsize=(8, 6))

# Graficar cada cluster con un color diferente
for cluster in sorted(tabla["cluster"].unique()):
    datos_cluster = tabla[tabla["cluster"] == cluster]
    ax.scatter(datos_cluster["pca_1"], datos_cluster["pca_2"], label=f"Cluster {cluster}")

    # Añadir etiquetas con los IDs de usuario en el gráfico
    for _, fila in datos_cluster.iterrows():
        ax.text(fila["pca_1"] + 0.03, fila["pca_2"] + 0.03, fila["usuario_id"], fontsize=8)

# Configurar etiquetas y leyenda del gráfico
ax.set_title("Usuarios segmentados")
ax.set_xlabel("Componente principal 1")
ax.set_ylabel("Componente principal 2")
ax.legend()
ax.grid(True)

# Mostrar el gráfico en Streamlit
st.pyplot(fig)