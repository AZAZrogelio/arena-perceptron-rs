use std::collections::VecDeque;

pub struct Cola<T> {
    datos: VecDeque<T>,
}

impl<T> Cola<T> {
    pub fn new() -> Self {
        Cola {
            datos: VecDeque::new(),
        }
    }

    // BFS encola al final
    pub fn add(&mut self, dato: T) {
        self.datos.push_back(dato);
    }

    // BFS desencola por el frente
    pub fn pop(&mut self) -> Option<T> {
        self.datos.pop_front()
    }

    pub fn es_vacia(&self) -> bool {
        self.datos.is_empty()
    }
}

impl<T> Default for Cola<T> {
    fn default() -> Self {
        Self::new()
    }
}
