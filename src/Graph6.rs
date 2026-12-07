use std::fmt;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

/// Prefijo opcional definido en la especificación oficial del formato graph6.
pub(crate) const CABECERA_GRAPH6: &str = ">>graph6<<";

/// Errores posibles al decodificar cadenas o archivos en formato graph6 (`.g6`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ErrorGraph6 {
    CadenaVacia,
    CaracterInvalido { posicion: usize, byte: u8 },
    CabeceraIncompleta,
    TamanoNoSoportado(u64),
    LongitudInvalida { esperados: usize, encontrados: usize },
    RellenoInvalido,
    ErrorIo(String),
    ErrorEnLinea { linea: usize, detalle: Box<ErrorGraph6> },
}

impl fmt::Display for ErrorGraph6 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ErrorGraph6::CadenaVacia => write!(f, "La cadena graph6 está vacía"),
            ErrorGraph6::CaracterInvalido { posicion, byte } => write!(
                f,
                "Carácter inválido en posición {} (byte {}, rango válido 63..=126)",
                posicion, byte
            ),
            ErrorGraph6::CabeceraIncompleta => {
                write!(f, "Cabecera de número de vértices graph6 incompleta")
            }
            ErrorGraph6::TamanoNoSoportado(n) => {
                write!(f, "Número de vértices {} fuera de rango soportado", n)
            }
            ErrorGraph6::LongitudInvalida {
                esperados,
                encontrados,
            } => write!(
                f,
                "Longitud de matriz de adyacencia inválida: se esperaban {} bytes y llegaron {}",
                esperados, encontrados
            ),
            ErrorGraph6::RellenoInvalido => {
                write!(f, "Los bits de relleno del último byte graph6 deben ser 0")
            }
            ErrorGraph6::ErrorIo(msg) => write!(f, "Error de lectura de archivo graph6: {}", msg),
            ErrorGraph6::ErrorEnLinea { linea, detalle } => {
                write!(f, "Error en línea {} del benchmark graph6: {}", linea, detalle)
            }
        }
    }
}

impl std::error::Error for ErrorGraph6 {}

/// Representación intermedia decodificada de un grafo simple no dirigido en formato graph6.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DatosGraph6 {
    pub num_vertices: usize,
    pub aristas: Vec<(usize, usize)>,
}

/// Decodifica una sola cadena en formato graph6 (admite el prefijo opcional `>>graph6<<`).
///
/// Soporta los tres formatos de codificación de `n` de la especificación de Brendan McKay:
/// - `0 <= n <= 62` (1 byte)
/// - `63 <= n <= 258_047` (4 bytes: `~` + 3 bytes de 6 bits)
/// - `258_048 <= n <= 68_719_476_735` (8 bytes: `~~` + 6 bytes de 6 bits)
pub fn decodificar_graph6(entrada: &str) -> Result<DatosGraph6, ErrorGraph6> {
    let limpia = entrada
        .trim()
        .strip_prefix(CABECERA_GRAPH6)
        .unwrap_or(entrada.trim())
        .trim();

    if limpia.is_empty() {
        return Err(ErrorGraph6::CadenaVacia);
    }

    let bytes = limpia.as_bytes();
    for (posicion, &byte) in bytes.iter().enumerate() {
        if !(63..=126).contains(&byte) {
            return Err(ErrorGraph6::CaracterInvalido { posicion, byte });
        }
    }

    let (num_vertices, offset) = decodificar_num_vertices(bytes)?;

    let total_bits = num_vertices
        .checked_mul(num_vertices.saturating_sub(1))
        .map(|v| v / 2)
        .ok_or(ErrorGraph6::TamanoNoSoportado(num_vertices as u64))?;

    let bytes_esperados = total_bits.div_ceil(6);
    let datos_aristas = &bytes[offset..];

    if datos_aristas.len() != bytes_esperados {
        return Err(ErrorGraph6::LongitudInvalida {
            esperados: bytes_esperados,
            encontrados: datos_aristas.len(),
        });
    }

    // Validamos que los bits sobrantes de relleno en el último byte sean 0
    let bits_relleno = bytes_esperados * 6 - total_bits;
    if bits_relleno > 0 {
        let ultimo_valor = datos_aristas[bytes_esperados - 1] - 63;
        let mascara_relleno = (1u8 << bits_relleno) - 1;
        if (ultimo_valor & mascara_relleno) != 0 {
            return Err(ErrorGraph6::RellenoInvalido);
        }
    }

    let mut aristas = Vec::new();
    let mut bit_idx = 0usize;

    // Triángulo superior estricto recorrido columna por columna: (0,1), (0,2), (1,2), (0,3), ...
    for j in 1..num_vertices {
        for i in 0..j {
            let valor_byte = datos_aristas[bit_idx / 6] - 63;
            let desplazamiento = 5 - (bit_idx % 6);
            if ((valor_byte >> desplazamiento) & 1) == 1 {
                aristas.push((i, j));
            }
            bit_idx += 1;
        }
    }

    Ok(DatosGraph6 {
        num_vertices,
        aristas,
    })
}

/// Decodifica múltiples grafos en formato graph6 separados por salto de línea
/// (útil para cargar suites o archivos `.g6` de benchmarks).
pub fn decodificar_lista_graph6(contenido: &str) -> Result<Vec<DatosGraph6>, ErrorGraph6> {
    let mut grafos = Vec::new();

    for (idx, linea_raw) in contenido.lines().enumerate() {
        let linea = linea_raw.trim();
        if linea.is_empty() || linea == CABECERA_GRAPH6 {
            continue;
        }

        let datos = decodificar_graph6(linea).map_err(|detalle| ErrorGraph6::ErrorEnLinea {
            linea: idx + 1,
            detalle: Box::new(detalle),
        })?;
        grafos.push(datos);
    }

    Ok(grafos)
}

/// Resumen estadístico de un archivo de benchmark `.g6`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResumenBenchmarkGraph6 {
    pub ruta: PathBuf,
    pub total_grafos: usize,
    pub min_vertices: usize,
    pub max_vertices: usize,
    pub min_aristas: usize,
    pub max_aristas: usize,
}

/// Lista recursivamente todos los archivos con extensión `.g6` (insensible a mayúsculas)
/// dentro de un directorio y sus subdirectorios, ordenados por ruta.
pub fn listar_archivos_graph6<P: AsRef<Path>>(directorio: P) -> Result<Vec<PathBuf>, ErrorGraph6> {
    let mut archivos = Vec::new();
    recolectar_archivos_graph6_recursivo(directorio.as_ref(), &mut archivos)?;
    archivos.sort();
    Ok(archivos)
}

fn recolectar_archivos_graph6_recursivo(
    directorio: &Path,
    salida: &mut Vec<PathBuf>,
) -> Result<(), ErrorGraph6> {
    let entradas =
        fs::read_dir(directorio).map_err(|e| ErrorGraph6::ErrorIo(e.to_string()))?;

    for entrada in entradas {
        let path = entrada
            .map_err(|e| ErrorGraph6::ErrorIo(e.to_string()))?
            .path();
        if path.is_dir() {
            recolectar_archivos_graph6_recursivo(&path, salida)?;
        } else if path.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .map(|ext| ext.eq_ignore_ascii_case("g6"))
                .unwrap_or(false)
        {
            salida.push(path);
        }
    }

    Ok(())
}

/// Valida y calcula estadísticas de un archivo `.g6` leyendo línea a línea (bajo uso de memoria).
pub fn estadisticas_archivo_graph6<P: AsRef<Path>>(
    ruta: P,
) -> Result<ResumenBenchmarkGraph6, ErrorGraph6> {
    let ruta_buf = ruta.as_ref().to_path_buf();
    let archivo = File::open(&ruta_buf).map_err(|e| ErrorGraph6::ErrorIo(e.to_string()))?;
    let lector = BufReader::new(archivo);

    let mut total_grafos = 0usize;
    let mut min_vertices = usize::MAX;
    let mut max_vertices = 0usize;
    let mut min_aristas = usize::MAX;
    let mut max_aristas = 0usize;

    for (idx, linea_res) in lector.lines().enumerate() {
        let linea_raw = linea_res.map_err(|e| ErrorGraph6::ErrorIo(e.to_string()))?;
        let linea = linea_raw.trim();
        if linea.is_empty() || linea == CABECERA_GRAPH6 {
            continue;
        }

        let datos = decodificar_graph6(linea).map_err(|detalle| ErrorGraph6::ErrorEnLinea {
            linea: idx + 1,
            detalle: Box::new(detalle),
        })?;

        total_grafos += 1;
        min_vertices = min_vertices.min(datos.num_vertices);
        max_vertices = max_vertices.max(datos.num_vertices);
        min_aristas = min_aristas.min(datos.aristas.len());
        max_aristas = max_aristas.max(datos.aristas.len());
    }

    if total_grafos == 0 {
        min_vertices = 0;
        min_aristas = 0;
    }

    Ok(ResumenBenchmarkGraph6 {
        ruta: ruta_buf,
        total_grafos,
        min_vertices,
        max_vertices,
        min_aristas,
        max_aristas,
    })
}

fn decodificar_num_vertices(bytes: &[u8]) -> Result<(usize, usize), ErrorGraph6> {
    if bytes[0] < 126 {
        return Ok(((bytes[0] - 63) as usize, 1));
    }

    if bytes.len() < 4 {
        return Err(ErrorGraph6::CabeceraIncompleta);
    }

    let (n_u64, offset) = if bytes[1] < 126 {
        let n = (((bytes[1] - 63) as u64) << 12)
            | (((bytes[2] - 63) as u64) << 6)
            | ((bytes[3] - 63) as u64);
        (n, 4)
    } else {
        if bytes.len() < 8 {
            return Err(ErrorGraph6::CabeceraIncompleta);
        }
        let mut n = 0u64;
        for &b in &bytes[2..8] {
            n = (n << 6) | ((b - 63) as u64);
        }
        (n, 8)
    };

    if n_u64 > u32::MAX as u64 {
        return Err(ErrorGraph6::TamanoNoSoportado(n_u64));
    }

    let n = usize::try_from(n_u64).map_err(|_| ErrorGraph6::TamanoNoSoportado(n_u64))?;
    Ok((n, offset))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodificar_grafos_base() {
        // Grafo vacío (n=0)
        let g0 = decodificar_graph6("?").unwrap();
        assert_eq!(g0.num_vertices, 0);
        assert!(g0.aristas.is_empty());

        // K1 (n=1)
        let g1 = decodificar_graph6("@").unwrap();
        assert_eq!(g1.num_vertices, 1);
        assert!(g1.aristas.is_empty());

        // K2 (n=2, 1 arista)
        let k2 = decodificar_graph6("A_").unwrap();
        assert_eq!(k2.num_vertices, 2);
        assert_eq!(k2.aristas, vec![(0, 1)]);

        // Triángulo K3 (n=3, 3 aristas)
        let k3 = decodificar_graph6("Bw").unwrap();
        assert_eq!(k3.num_vertices, 3);
        assert_eq!(k3.aristas, vec![(0, 1), (0, 2), (1, 2)]);

        // Ejemplo clásico de McKay: DqK (ciclo C5)
        let c5 = decodificar_graph6("DqK").unwrap();
        assert_eq!(c5.num_vertices, 5);
        assert_eq!(c5.aristas, vec![(0, 1), (0, 2), (1, 3), (2, 4), (3, 4)]);

        // K5 completo
        let k5 = decodificar_graph6("D~{").unwrap();
        assert_eq!(k5.num_vertices, 5);
        assert_eq!(k5.aristas.len(), 10);
    }

    #[test]
    fn decodificar_con_cabecera_y_petersen() {
        // Grafo de Petersen (10 vértices, 15 aristas) con cabecera >>graph6<<
        let petersen = decodificar_graph6(">>graph6<<IheA@GUAo").unwrap();
        assert_eq!(petersen.num_vertices, 10);
        assert_eq!(petersen.aristas.len(), 15);
        assert!(petersen.aristas.contains(&(0, 1)));
        assert!(petersen.aristas.contains(&(0, 4)));
        assert!(petersen.aristas.contains(&(0, 5)));
        assert!(petersen.aristas.contains(&(5, 7)));
        assert!(!petersen.aristas.contains(&(0, 2)));
        assert!(!petersen.aristas.contains(&(5, 6)));
    }

    #[test]
    fn decodificar_grafo_grande_cabecera_4_bytes() {
        // n = 63 con una sola arista entre vértice 0 y vértice 1
        // N(63) = "~??~", total_bits = 63*62/2 = 1953 -> 326 bytes
        // Primer bit en 1 -> primer byte de aristas = 32 + 63 = 95 ('_'), resto 325 bytes '?'
        let mut g6 = String::from("~??~_");
        g6.push_str(&"?".repeat(325));

        let datos = decodificar_graph6(&g6).unwrap();
        assert_eq!(datos.num_vertices, 63);
        assert_eq!(datos.aristas, vec![(0, 1)]);
    }

    #[test]
    fn rechazar_entradas_invalidas() {
        assert_eq!(decodificar_graph6("   "), Err(ErrorGraph6::CadenaVacia));
        assert!(matches!(
            decodificar_graph6("D!{"),
            Err(ErrorGraph6::CaracterInvalido { posicion: 1, .. })
        ));
        assert_eq!(decodificar_graph6("~??"), Err(ErrorGraph6::CabeceraIncompleta));
        assert!(matches!(
            decodificar_graph6("D~"),
            Err(ErrorGraph6::LongitudInvalida {
                esperados: 2,
                encontrados: 1
            })
        ));
        // A~ tiene bits 111111 pero K2 solo usa 1 bit -> los 5 bits de relleno no son 0
        assert_eq!(decodificar_graph6("A~"), Err(ErrorGraph6::RellenoInvalido));
    }
}
