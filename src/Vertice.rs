use crate::Grafos::Arista;
use crate::ListasD::ListaD;
use crate::NodoD::Enlace;

#[derive(Debug, Clone)]
pub struct Vertice<T> {
    pub dato: T,
    pub vecinos: ListaD<Arista<T>>,
}

impl<T> Vertice<T> {
    pub fn new(d: T) -> Self {
        Vertice {
            dato: d,
            vecinos: ListaD::nueva(),
        }
    }

    pub fn insertar_vecino(&mut self, arista: Arista<T>) {
        self.vecinos.insertar_al_final(arista);
    }

    // CORRECCIÓN: Buscamos manualmente comprobando el .destino de la arista
    pub fn buscar_vecino(&self, v: T) -> bool
    where
        T: PartialEq,
    {
        let mut aux = self.vecinos.p.clone();
        while let Some(nodo) = aux {
            if nodo.borrow().d.destino == v {
                return true;
            }
            let sig = nodo.borrow().get_s();
            aux = sig;
        }
        false
    }

    // CORRECCIÓN: Primero encontramos la Arista exacta, y luego se la pasamos a la ListaD para que la elimine
    pub fn eliminar_vecino(&mut self, v: T) -> bool
    where
        T: PartialEq + Clone, // Necesitamos Clone para copiar la arista que vamos a eliminar
    {
        let mut arista_a_eliminar = None;
        let mut aux = self.vecinos.p.clone();

        // Buscamos la arista
        while let Some(nodo) = aux {
            if nodo.borrow().d.destino == v {
                arista_a_eliminar = Some(nodo.borrow().d.clone());
                break;
            }
            let sig = nodo.borrow().get_s();
            aux = sig;
        }

        // Si encontramos la arista, le pedimos a la lista que la elimine
        if let Some(arista) = arista_a_eliminar {
            self.vecinos.eliminar(arista)
        } else {
            false
        }
    }

    // CORRECCIÓN: El tipo de retorno ahora es Enlace<Arista<T>>
    pub fn obtener_vecino(&self, v: T) -> Enlace<Arista<T>>
    where
        T: PartialEq,
    {
        let mut aux = self.vecinos.p.clone();
        while let Some(nodo) = aux {
            if nodo.borrow().d.destino == v {
                return Some(nodo.clone()); // Devolvemos el nodo completo
            }
            let sig = nodo.borrow().get_s();
            aux = sig;
        }
        None
    }

    pub fn mostrar_vecinos(&self)
    where
        T: std::fmt::Debug, // Arista<T> heredará el Debug gracias al #[derive(Debug)] que le pusimos
    {
        self.vecinos.mostrar();
    }
}
