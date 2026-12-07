#![allow(non_snake_case)]

pub mod Colas;
pub mod Grafos;
pub mod ListasD;
pub mod Neurona;
pub mod NodoD;
pub mod Pilas;
pub mod Vertice;

use crate::Grafos::Grafo;

fn main() {
    println!("=== PRUEBA CON EL GRAFO DE PETERSEN ===");

    // 1. Creamos el grafo con 10 vértices (0..=4 pentágono exterior, 5..=9 estrella interior)
    let mut petersen: Grafo<u32> = Grafo::new();
    for v in 0..10 {
        petersen.add_vertice(v);
    }

    let peso_inicial = 1.0;

    // 2. Pentágono exterior (ciclo de 5): 0-1-2-3-4-0
    let pentagono_exterior = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)];
    for (u, v) in pentagono_exterior {
        petersen.add_arista_no_dirigida(u, v, peso_inicial);
    }

    // 3. Estrella interior (pentagrama): 5-7-9-6-8-5
    let estrella_interior = [(5, 7), (7, 9), (9, 6), (6, 8), (8, 5)];
    for (u, v) in estrella_interior {
        petersen.add_arista_no_dirigida(u, v, peso_inicial);
    }

    // 4. Radios que conectan el pentágono exterior con la estrella interior
    let radios = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)];
    for (u, v) in radios {
        petersen.add_arista_no_dirigida(u, v, peso_inicial);
    }

    // 5. Mostramos la estructura del grafo (cada vértice debe tener grado 3)
    petersen.mostrar_grafo();

    // 6. Recorridos DFS y BFS (inician en el vértice 0)
    println!("\n--- Búsqueda en Profundidad (DFS) ---");
    petersen.mostrar_por_dfs();

    println!("\n--- Búsqueda en Anchura (BFS) ---");
    petersen.mostrar_por_bfs();

    // 7. Pruebas de adyacencia
    println!("\n--- Pruebas de Adyacencia ---");
    petersen.son_adyacentes(0, 5); // SÍ (radio)
    petersen.son_adyacentes(5, 7); // SÍ (estrella interior)
    petersen.son_adyacentes(0, 2); // NO
    petersen.son_adyacentes(5, 6); // NO
}
