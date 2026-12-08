use crate::NodoD::{Enlace, NodoD};
use std::cell::RefCell;
use std::fmt;
use std::rc::Rc;

pub struct ListaD<T> {
    pub p: Enlace<T>,
    pub f: Enlace<T>,
}

impl<T> ListaD<T> {
    pub fn nueva() -> Self {
        ListaD { p: None, f: None }
    }

    pub fn es_vacia(&self) -> bool {
        self.p.is_none()
    }

    pub fn insertar_al_final(&mut self, dato: T) {
        let q = Rc::new(RefCell::new(NodoD::nuevo(dato)));

        match self.f.take() {
            None => {
                self.p = Some(Rc::clone(&q));
                self.f = Some(q);
            }
            Some(ultimo) => {
                ultimo.borrow_mut().set_s(Some(Rc::clone(&q)));
                q.borrow_mut().set_a(Some(Rc::clone(&ultimo)));
                self.f = Some(q);
            }
        }
    }
    pub fn insertar_al_inicio(&mut self, dato: T) {
        let q = Rc::new(RefCell::new(NodoD::nuevo(dato)));

        match self.p.take() {
            None => {
                self.p = Some(Rc::clone(&q));
                self.f = Some(q);
            }
            Some(primero) => {
                primero.borrow_mut().set_a(Some(Rc::clone(&q)));
                q.borrow_mut().set_s(Some(Rc::clone(&primero)));
                self.p = Some(q);
            }
        }
    }
    pub fn pop_inicio(&mut self) -> NodoD<T> {
        if self.es_vacia() {
            panic!("La lista esta vacia");
        }

        let q = self.p.take().unwrap();

        self.p = q.borrow().get_s();

        if let Some(nuevo_primero) = self.p.as_ref() {
            nuevo_primero.borrow_mut().set_a(None);
        } else {
            self.f = None;
        }

        q.borrow_mut().set_s(None);

        Rc::try_unwrap(q)
            .ok()
            .expect("Múltiples referencias")
            .into_inner()
    }
    pub fn pop_fin(&mut self) -> NodoD<T> {
        if self.es_vacia() {
            panic!("La lista esta vacia");
        }

        let q = self.f.take().unwrap();

        self.f = q.borrow().get_a();

        if let Some(nuevo_ultimo) = self.f.as_ref() {
            nuevo_ultimo.borrow_mut().set_s(None);
        } else {
            self.p = None;
        }

        q.borrow_mut().set_a(None);

        Rc::try_unwrap(q)
            .ok()
            .expect("Múltiples referencias")
            .into_inner()
    }
    pub fn nelement(&self) -> u32 {
        if self.es_vacia() {
            return 0;
        }
        let mut cont: u32 = 0;
        let mut aux = self.p.clone();
        while let Some(nodo_actual) = aux {
            cont += 1;
            aux = nodo_actual.borrow().get_s();
        }
        cont
    }
    pub fn search(&self, dato: T) -> Enlace<T>
    where
        T: PartialEq,
    {
        let mut aux = self.p.clone();

        while let Some(nodo_actual) = aux {
            if nodo_actual.borrow().d == dato {
                return Some(nodo_actual.clone());
            }
            let siguiente = nodo_actual.borrow().get_s();
            aux = siguiente;
        }

        None
    }
    // 2. Método Eliminar
    // Busca un dato, desenlaza el nodo de la lista y retorna true si se eliminó con éxito
    pub fn eliminar(&mut self, dato: T) -> bool
    where
        T: PartialEq,
    {
        let mut aux = self.p.clone();

        while let Some(nodo_actual) = aux {
            if nodo_actual.borrow().d == dato {
                let ant = nodo_actual.borrow().get_a();
                let sig = nodo_actual.borrow().get_s();

                // Actualizamos el puntero 'siguiente' del nodo anterior (si existe)
                if let Some(nodo_ant) = ant.as_ref() {
                    nodo_ant.borrow_mut().set_s(sig.clone());
                } else {
                    // Si no hay nodo anterior, estábamos eliminando la cabeza (p)
                    self.p = sig.clone();
                }

                // Actualizamos el puntero 'anterior' del nodo siguiente (si existe)
                if let Some(nodo_sig) = sig.as_ref() {
                    nodo_sig.borrow_mut().set_a(ant.clone());
                } else {
                    // Si no hay nodo siguiente, estábamos eliminando la cola (f)
                    self.f = ant.clone();
                }

                // Limpiamos los enlaces del nodo a eliminar para evitar fugas de memoria por ciclos
                nodo_actual.borrow_mut().set_s(None);
                nodo_actual.borrow_mut().set_a(None);

                return true;
            }

            let siguiente = nodo_actual.borrow().get_s();
            aux = siguiente;
        }

        false // No se encontró el dato
    }

    // 3. Método Mostrar
    // Imprime la lista completa desde el inicio al fin
    // Requiere que el tipo T implemente la interfaz Display (para poder imprimirse en consola)
    pub fn mostrar(&self)
    where
        T: std::fmt::Debug,
    {
        let mut aux = self.p.clone();
        print!("Lista: ");

        while let Some(nodo_actual) = aux {
            print!("[{:?}] <-> ", nodo_actual.borrow().d);
            let siguiente = nodo_actual.borrow().get_s();
            aux = siguiente;
        }

        println!("None");
    }
}

impl<T> Default for ListaD<T> {
    fn default() -> Self {
        Self::nueva()
    }
}

impl<T: Clone> Clone for ListaD<T> {
    fn clone(&self) -> Self {
        let mut copia = ListaD::nueva();
        let mut aux = self.p.clone();
        while let Some(nodo) = aux {
            copia.insertar_al_final(nodo.borrow().d.clone());
            aux = nodo.borrow().get_s();
        }
        copia
    }
}

impl<T: fmt::Debug> fmt::Debug for ListaD<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut list = f.debug_list();
        let mut aux = self.p.clone();
        while let Some(nodo) = aux {
            list.entry(&nodo.borrow().d);
            aux = nodo.borrow().get_s();
        }
        list.finish()
    }
}

impl<T> Drop for ListaD<T> {
    fn drop(&mut self) {
        self.f.take();
        while let Some(nodo) = self.p.take() {
            self.p = nodo.borrow_mut().s.take();
        }
    }
}
