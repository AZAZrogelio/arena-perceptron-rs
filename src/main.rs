#![allow(non_snake_case)]

pub mod AnalisisDePerdida;
pub mod Colas;
pub mod GpuCuda;
pub mod Grafos;
pub mod Graph6;
pub mod ListasD;
pub mod Neurona;
pub mod NodoD;
pub mod Pilas;
pub mod PrediccionRelacion;
pub mod Vertice;
pub mod estadisticas;

use crate::AnalisisDePerdida::AnalisisDePerdida as MotorPerdida;
use crate::Neurona::FuncionActivacion;
use crate::PrediccionRelacion::{
    ParejaCupid, PerfilPersona, PredictorRelacionCupid, leer_pareja_interactiva,
};
use crate::estadisticas::Estadisticas;
use std::env;
use std::path::Path;
use std::time::Duration;

// ============================================================================
// PANEL DE CONFIGURACIÓN DEL LABORATORIO (modifica estos valores a tu gusto)
// ============================================================================
/// Ruta de la base de datos de grafos `.g6` (busca también en subcarpetas).
const DIRECTORIO_GRAFOS: &str = "src/base_de_datos";

/// Ruta de la base de datos Cupid Algorithm para el entrenamiento final.
const ARCHIVO_CUPID_CSV: &str = "src/base_de_datos_Entrenamiento/cupid_algorithm_dataset.csv";

/// Tiempo delimitado por iteración en milisegundos (200 ms = 0.2 s; ej. 2000 = 2.0 s).
const TIEMPO_POR_ITERACION_MS: u64 = 400;

/// Límite de grafos por archivo `.g6`.
/// `None` = SIN LÍMITE (procesa absolutamente todos los grafos de todos los archivos).
/// Si deseas limitar manualmente, cambia a `Some(50)`, `Some(100)`, etc.
const LIMITE_GRAFOS_POR_ARCHIVO: Option<usize> = None;

/// Número de hilos de CPU.
/// `None` = usa todos los hilos disponibles del procesador (12 hilos en Ryzen 5 5600G).
const NUM_HILOS_CPU: Option<usize> = None;

/// `true` = modo híbrido CPU (Ryzen) + GPU NVIDIA (RTX 4060 vía CUDA/PTX nativo).
/// `false` = solo CPU multihilo (12 grafos simultáneos, 1 hilo dedicado por grafo durante 0.2s).
const USAR_GPU_RTX: bool = true;

/// Cuántos grafos corren en paralelo en la RTX 4060 durante cada ventana de `TIEMPO_POR_ITERACION_MS`.
/// Fórmula del tiempo total ≈ (Total de grafos / GRAFOS_SIMULTANEOS_GPU) * (TIEMPO_POR_ITERACION_MS / 1000).
/// - Ej. 256 -> ~16 s para 20,271 grafos (cada grafo recibe miles de pasos reales en 0.2s).
/// - Ej. 64  -> ~64 s para 20,271 grafos (aún más pasos por grafo).
/// - Ej. 24  -> ~2.8 min (1 grafo dedicado por cada SM de la RTX 4060).
/// - Ej. 1   -> 0.2s secuencial estricto por cada grafo (~67 min para 20,271 grafos).
const GRAFOS_SIMULTANEOS_GPU: usize = 256;

/// Hiperparámetros físicos / neuronales de la propagación recurrente (RNN + BPTT).
const ENERGIA_INICIAL: f64 = 1.0;
const OBJETIVO_ESPERADO: f64 = 0.85;
const TASA_APRENDIZAJE: f64 = 0.05;
const FUNCION_ACTIVACION_GRAFO: FuncionActivacion = FuncionActivacion::Sigmoide;

/// Parámetros del torneo de redes neuronales de grafos completos sobre Cupid Algorithm.
/// - `PASOS_PROPAGACION_GRAFO_CUPID`: rondas de paso de mensajes por las aristas del grafo.
/// - `EPOCAS_ENTRENAMIENTO_CUPID`: épocas de entrenamiento sobre el conjunto train (80,000 parejas).
/// - `LIMITE_ENTRENAMIENTO_CUPID`: `None` = las 80,000 parejas completas; `Some(k)` para limitar.
const PASOS_PROPAGACION_GRAFO_CUPID: usize = 2;
const EPOCAS_ENTRENAMIENTO_CUPID: usize = 3;
const LIMITE_ENTRENAMIENTO_CUPID: Option<usize> = None;
const TOP_K_REPORTE: usize = 5;

/// Archivo CSV donde `estadisticas.rs` guarda todas las métricas por topología (para graficar).
const ARCHIVO_SALIDA_ESTADISTICAS: &str = "resultados_estadisticas_topologias.csv";
// ============================================================================

fn main() {
    let dir_db = Path::new(DIRECTORIO_GRAFOS);
    let ruta_cupid = Path::new(ARCHIVO_CUPID_CSV);

    // Opcionalmente puedes sobreescribir desde consola sin recompilar:
    //   cargo run --release            -> usa la configuración de arriba (SIN límite, 0.2s, GPU+CPU)
    //   cargo run --release -- 50      -> pone límite temporal de 50 grafos por archivo
    //   cargo run --release -- --cpu   -> fuerza ejecución solo en CPU multihilo
    let args: Vec<String> = env::args().skip(1).collect();
    let solo_cpu = args.iter().any(|a| a == "--cpu");
    let limite_por_archivo: Option<usize> = args
        .iter()
        .find_map(|a| a.parse::<usize>().ok())
        .or(LIMITE_GRAFOS_POR_ARCHIVO);

    // === FASE 1: Experimento paralelo híbrido (Ryzen 5 5600G + RTX 4060) sobre TODOS los .g6 ===
    let mut analisis = MotorPerdida::new()
        .con_usar_gpu(USAR_GPU_RTX && !solo_cpu)
        .con_tamano_lote_gpu(GRAFOS_SIMULTANEOS_GPU)
        .con_hiperparametros(
            ENERGIA_INICIAL,
            OBJETIVO_ESPERADO,
            TASA_APRENDIZAJE,
            FUNCION_ACTIVACION_GRAFO,
        );
    analisis.duracion_por_iteracion = Duration::from_millis(TIEMPO_POR_ITERACION_MS);
    if let Some(hilos) = NUM_HILOS_CPU {
        analisis.num_hilos = hilos.max(1);
    }

    println!(
        "Iniciando AnalisisDePerdida en '{}' | Límite: {:?} | Hilos CPU: {} | GPU: {} | Tiempo: {:.2}s\n",
        dir_db.display(),
        limite_por_archivo,
        analisis.num_hilos,
        if analisis.usar_gpu {
            "Activada (auto-detección CUDA)"
        } else {
            "Desactivada (solo CPU)"
        },
        analisis.duracion_por_iteracion.as_secs_f64()
    );

    let ok_fase1 = match analisis.analizar_directorio_g6(dir_db, limite_por_archivo) {
        Ok(_) => {
            analisis.mostrar_reporte(TOP_K_REPORTE);
            true
        }
        Err(err) => {
            eprintln!("Error ejecutando AnalisisDePerdida: {}", err);
            false
        }
    };

    if !ok_fase1 {
        return;
    }

    // === FASE 2: Torneo en paralelo de los MEJORES GRAFOS de cada archivo `.g6` en Cupid ===
    let mejores_grafos = analisis.mejores_por_archivo();
    println!(
        "\nLanzando torneo en paralelo de {} topologías ganadoras (.g6) como Redes Neuronales de Grafo sobre Cupid...",
        mejores_grafos.len()
    );

    match PredictorRelacionCupid::entrenar_torneo_grafos(
        ruta_cupid,
        &mejores_grafos,
        PASOS_PROPAGACION_GRAFO_CUPID,
        EPOCAS_ENTRENAMIENTO_CUPID,
        LIMITE_ENTRENAMIENTO_CUPID,
        analisis.num_hilos,
    ) {
        Ok(predictor) => {
            predictor.mostrar_resumen_entrenamiento();

            // === FASE 3: Estadísticas multidimensionales (física, memoria, XOR no lineal, robustez) ===
            let stats = Estadisticas::analizar_topologias(
                &mejores_grafos,
                &predictor.candidatos,
                analisis.num_hilos,
            );
            stats.mostrar_tablero();
            if let Err(err) = stats.exportar_csv(ARCHIVO_SALIDA_ESTADISTICAS) {
                eprintln!("No se pudo exportar CSV de estadísticas: {}", err);
            } else {
                println!(
                    "\n[Estadisticas] Tabla completa exportada en '{}'.",
                    ARCHIVO_SALIDA_ESTADISTICAS
                );
            }

            // === FASE 4: Detectar si la relación va por buen camino ===
            if let Some(mi_pareja) = leer_pareja_interactiva() {
                predictor.mostrar_diagnostico("TU RELACIÓN", &mi_pareja);
            } else {
                println!(
                    "\n(Modo demostración: ejecuta en una terminal interactiva y responde 's' para ingresar tus propios datos)"
                );

                let ejemplo_buen_camino = ParejaCupid {
                    persona_a: PerfilPersona {
                        edad: 25.0,
                        educacion: 3,
                        ubicacion: "Urban".to_string(),
                        campo_carrera: "Tech".to_string(),
                        ambicion_carrera: 0.72,
                        apertura: 0.70,
                        extraversion: 0.65,
                        amabilidad: 0.80,
                        responsabilidad: 0.78,
                        cronotipo: 0.45,
                        espontaneidad: 0.68,
                        lenguaje_amor: "Quality Time".to_string(),
                        expresividad_emocional: 0.76,
                    },
                    persona_b: PerfilPersona {
                        edad: 26.0,
                        educacion: 3,
                        ubicacion: "Urban".to_string(),
                        campo_carrera: "Tech".to_string(),
                        ambicion_carrera: 0.70,
                        apertura: 0.68,
                        extraversion: 0.60,
                        amabilidad: 0.82,
                        responsabilidad: 0.75,
                        cronotipo: 0.50,
                        espontaneidad: 0.64,
                        lenguaje_amor: "Quality Time".to_string(),
                        expresividad_emocional: 0.74,
                    },
                };

                let ejemplo_riesgo = ParejaCupid {
                    persona_a: PerfilPersona {
                        edad: 22.0,
                        educacion: 1,
                        ubicacion: "Rural".to_string(),
                        campo_carrera: "Creative Arts".to_string(),
                        ambicion_carrera: 0.15,
                        apertura: 0.25,
                        extraversion: 0.90,
                        amabilidad: 0.25,
                        responsabilidad: 0.20,
                        cronotipo: 0.90,
                        espontaneidad: 0.92,
                        lenguaje_amor: "Physical Touch".to_string(),
                        expresividad_emocional: 0.90,
                    },
                    persona_b: PerfilPersona {
                        edad: 46.0,
                        educacion: 5,
                        ubicacion: "Urban".to_string(),
                        campo_carrera: "Law".to_string(),
                        ambicion_carrera: 0.92,
                        apertura: 0.85,
                        extraversion: 0.15,
                        amabilidad: 0.85,
                        responsabilidad: 0.92,
                        cronotipo: 0.10,
                        espontaneidad: 0.15,
                        lenguaje_amor: "Receiving Gifts".to_string(),
                        expresividad_emocional: 0.18,
                    },
                };

                predictor.mostrar_diagnostico("Ejemplo A (alta afinidad)", &ejemplo_buen_camino);
                predictor.mostrar_diagnostico("Ejemplo B (alta fricción)", &ejemplo_riesgo);
            }
        }
        Err(err) => {
            eprintln!("Error entrenando predictor Cupid: {}", err);
        }
    }
}
