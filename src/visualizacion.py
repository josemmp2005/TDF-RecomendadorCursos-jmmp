# =============================================================================
# Módulo de Visualización - Visualización de Clusters y Análisis
# =============================================================================
# Este módulo proporciona funciones para visualizar clusters
# y generar resúmenes estadísticos de los segmentos de usuario.
# =============================================================================

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from preprocesado import construir_tabla_usuarios


def visualizar_clusters():
    # Visualizar los clusters en un gráfico 2D usando PCA
    # Cargar datos de usuarios clusterizados
    tabla = pd.read_csv("data/usuarios_clusterizados.csv")

    # Características utilizadas en el modelo de clustering
    columnas_modelo = [
        "num_cursos_vistos",
        "num_cursos_completados",
        "progreso_medio",
        "valoracion_media",
        "frecuencia_acceso_semanal",
        "tiempo_medio_sesion",
        "porcentaje_finalizacion"
    ]

    # Extraer características
    X = tabla[columnas_modelo]

    # Normalizar datos
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Reducir dimensionalidad a 2 componentes principales
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    # Agregar componentes principales a la tabla
    tabla["pca_1"] = X_pca[:, 0]
    tabla["pca_2"] = X_pca[:, 1]

    # Crear figura
    plt.figure(figsize=(8, 6))

    # Graficar cada cluster con color diferente
    for cluster in sorted(tabla["cluster"].unique()):
        datos_cluster = tabla[tabla["cluster"] == cluster]
        plt.scatter(
            datos_cluster["pca_1"],
            datos_cluster["pca_2"],
            label=f"Cluster {cluster}"
        )

        # Añadir etiquetas de usuario en el gráfico
        for _, fila in datos_cluster.iterrows():
            plt.text(fila["pca_1"] + 0.03, fila["pca_2"] + 0.03, fila["usuario_id"], fontsize=8)

    # Configurar etiquetas y leyenda
    plt.title("Visualización de usuarios segmentados con K-means")
    plt.xlabel("Componente principal 1")
    plt.ylabel("Componente principal 2")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def resumen_clusters():
    # Generar resumen estadístico de características por cluster
    tabla = pd.read_csv("data/usuarios_clusterizados.csv")

    # Calcular promedios de características por cluster
    resumen = tabla.groupby("cluster").agg({
        "num_cursos_vistos": "mean",
        "num_cursos_completados": "mean",
        "progreso_medio": "mean",
        "valoracion_media": "mean",
        "frecuencia_acceso_semanal": "mean",
        "tiempo_medio_sesion": "mean",
        "porcentaje_finalizacion": "mean"
    }).round(2)

    print("\nResumen por cluster:")
    print(resumen)


# Ejecutar visualizaciones si se ejecuta como script principal
if __name__ == "__main__":
    # Mostrar visualización de clusters
    visualizar_clusters()
    # Mostrar resumen estadístico de clusters
    resumen_clusters()