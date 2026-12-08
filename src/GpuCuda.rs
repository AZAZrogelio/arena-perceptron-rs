use crate::AnalisisDePerdida::{ResultadoPerdida, TareaGrafo};
use crate::Grafos::PuntoTemporalPerdida;
use crate::Graph6::decodificar_graph6;
use crate::Neurona::FuncionActivacion;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

const RTLD_LAZY: c_int = 1;
const CU_JIT_ERROR_LOG_BUFFER: u32 = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: u32 = 6;
const VENTANA_BPTT: usize = 5;

type GrafoDecodificado = (usize, usize, Vec<(usize, usize)>);
type ResultadoDecodificacionHilo = (Vec<GrafoDecodificado>, Vec<String>);

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

type CuInitFn = unsafe extern "C" fn(u32) -> i32;
type CuDeviceGetCountFn = unsafe extern "C" fn(*mut i32) -> i32;
type CuDeviceGetFn = unsafe extern "C" fn(*mut i32, i32) -> i32;
type CuDeviceGetNameFn = unsafe extern "C" fn(*mut c_char, i32, i32) -> i32;
type CuCtxCreateFn = unsafe extern "C" fn(*mut *mut c_void, u32, i32) -> i32;
type CuCtxDestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CuModuleLoadDataExFn =
    unsafe extern "C" fn(*mut *mut c_void, *const c_void, u32, *mut u32, *mut *mut c_void) -> i32;
type CuModuleUnloadFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CuModuleGetFunctionFn = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> i32;
type CuMemAllocFn = unsafe extern "C" fn(*mut u64, usize) -> i32;
type CuMemFreeFn = unsafe extern "C" fn(u64) -> i32;
type CuMemcpyHtoDFn = unsafe extern "C" fn(u64, *const c_void, usize) -> i32;
type CuMemcpyDtoHFn = unsafe extern "C" fn(*mut c_void, u64, usize) -> i32;
type CuMemsetD32Fn = unsafe extern "C" fn(u64, u32, usize) -> i32;
type CuLaunchKernelFn = unsafe extern "C" fn(
    *mut c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> i32;
type CuCtxSynchronizeFn = unsafe extern "C" fn() -> i32;

/// Kernels PTX nativos compilados en tiempo de ejecución (JIT) por el driver NVIDIA
/// directamente a código máquina de la RTX 4060 (sin requerir nvcc ni crates externos).
const PTX_RNN_KERNELS: &str = r#"
.version 7.0
.target sm_70
.address_size 64

.visible .entry prep_salidas(
    .param .u64 p_valor,
    .param .u64 p_peso_inh,
    .param .u64 p_hist_salida,
    .param .u32 p_n
) {
    .reg .pred %p<2>;
    .reg .u32 %r<5>;
    .reg .u64 %rd<9>;
    .reg .f32 %f<4>;

    ld.param.u32 %r1, [p_n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra DONE_PREP;

    ld.param.u64 %rd1, [p_valor];
    ld.param.u64 %rd2, [p_peso_inh];
    ld.param.u64 %rd3, [p_hist_salida];

    mul.wide.u32 %rd4, %r2, 4;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd7, %rd3, %rd4;

    ld.global.f32 %f1, [%rd5];
    ld.global.f32 %f2, [%rd6];
    mul.rn.f32 %f3, %f1, %f2;
    st.global.f32 [%rd7], %f3;

DONE_PREP:
    ret;
}

.visible .entry rnn_forward_step(
    .param .u64 p_row_ptr,
    .param .u64 p_src_idx,
    .param .u64 p_peso_arista,
    .param .u64 p_salidas_prev,
    .param .u64 p_valor,
    .param .u64 p_sesgo,
    .param .u64 p_hist_valor,
    .param .u64 p_energia_rec,
    .param .u32 p_n,
    .param .u32 p_func_id
) {
    .reg .pred %p<8>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<16>;

    ld.param.u32 %r1, [p_n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra DONE_FWD;

    ld.param.u64 %rd1, [p_row_ptr];
    ld.param.u64 %rd2, [p_src_idx];
    ld.param.u64 %rd3, [p_peso_arista];
    ld.param.u64 %rd4, [p_salidas_prev];
    ld.param.u64 %rd5, [p_valor];
    ld.param.u64 %rd6, [p_sesgo];
    ld.param.u64 %rd7, [p_hist_valor];
    ld.param.u64 %rd8, [p_energia_rec];
    ld.param.u32 %r9, [p_func_id];

    mul.wide.u32 %rd9, %r2, 4;
    add.u64 %rd10, %rd1, %rd9;
    ld.global.u32 %r5, [%rd10];
    ld.global.u32 %r6, [%rd10 + 4];

    setp.eq.u32 %p2, %r5, %r6;
    @%p2 bra NO_EDGES_FWD;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r7, %r5;

LOOP_FWD:
    setp.ge.u32 %p3, %r7, %r6;
    @%p3 bra END_LOOP_FWD;

    mul.wide.u32 %rd11, %r7, 4;
    add.u64 %rd12, %rd2, %rd11;
    ld.global.u32 %r8, [%rd12];
    mul.wide.u32 %rd13, %r8, 4;
    add.u64 %rd14, %rd4, %rd13;
    ld.global.f32 %f2, [%rd14];

    add.u64 %rd15, %rd3, %rd11;
    ld.global.f32 %f3, [%rd15];
    fma.rn.f32 %f1, %f2, %f3, %f1;

    add.u32 %r7, %r7, 1;
    bra LOOP_FWD;

END_LOOP_FWD:
    add.u64 %rd16, %rd6, %rd9;
    ld.global.f32 %f4, [%rd16];
    add.rn.f32 %f5, %f1, %f4;

    // func_id: 0 = Sigmoide, 1 = Relu, 2 = Tanh, 3 = Escalon
    setp.eq.u32 %p4, %r9, 0;
    @%p4 bra ACT_SIGMOIDE;
    setp.eq.u32 %p5, %r9, 1;
    @%p5 bra ACT_RELU;
    setp.eq.u32 %p6, %r9, 2;
    @%p6 bra ACT_TANH;

    // Escalon
    setp.ge.f32 %p7, %f5, 0f00000000;
    selp.f32 %f10, 0f3F800000, 0f00000000, %p7;
    bra STORE_FWD;

ACT_SIGMOIDE:
    neg.f32 %f6, %f5;
    max.f32 %f6, %f6, 0fC2A00000;
    min.f32 %f6, %f6, 0f42A00000;
    mul.rn.f32 %f7, %f6, 0f3FB8AA3B;
    ex2.approx.f32 %f8, %f7;
    add.rn.f32 %f9, %f8, 0f3F800000;
    rcp.rn.f32 %f10, %f9;
    bra STORE_FWD;

ACT_RELU:
    max.f32 %f10, %f5, 0f00000000;
    bra STORE_FWD;

ACT_TANH:
    mul.rn.f32 %f6, %f5, 0fC0000000;
    max.f32 %f6, %f6, 0fC2A00000;
    min.f32 %f6, %f6, 0f42A00000;
    mul.rn.f32 %f7, %f6, 0f3FB8AA3B;
    ex2.approx.f32 %f8, %f7;
    add.rn.f32 %f9, %f8, 0f3F800000;
    rcp.rn.f32 %f11, %f9;
    fma.rn.f32 %f10, %f11, 0f40000000, 0fBF800000;

STORE_FWD:
    add.u64 %rd17, %rd5, %rd9;
    st.global.f32 [%rd17], %f10;
    add.u64 %rd17, %rd7, %rd9;
    st.global.f32 [%rd17], %f10;
    add.u64 %rd17, %rd8, %rd9;
    st.global.f32 [%rd17], %f1;
    bra DONE_FWD;

NO_EDGES_FWD:
    add.u64 %rd17, %rd5, %rd9;
    ld.global.f32 %f12, [%rd17];
    add.u64 %rd17, %rd7, %rd9;
    st.global.f32 [%rd17], %f12;
    add.u64 %rd17, %rd8, %rd9;
    st.global.f32 [%rd17], %f12;

DONE_FWD:
    ret;
}

.visible .entry rnn_bptt_step(
    .param .u64 p_row_ptr,
    .param .u64 p_src_idx,
    .param .u64 p_peso_arista,
    .param .u64 p_salidas_prev,
    .param .u64 p_hist_valor,
    .param .u64 p_sesgo,
    .param .u64 p_peso_inh,
    .param .u64 p_err_futuro,
    .param .u64 p_err_anterior,
    .param .u32 p_n,
    .param .u32 p_es_ultimo,
    .param .u32 p_func_id,
    .param .f32 p_objetivo,
    .param .f32 p_lr
) {
    .reg .pred %p<9>;
    .reg .u32 %r<13>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<20>;

    ld.param.u32 %r1, [p_n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra DONE_BPTT;

    ld.param.u64 %rd1, [p_row_ptr];
    mul.wide.u32 %rd10, %r2, 4;
    add.u64 %rd11, %rd1, %rd10;
    ld.global.u32 %r5, [%rd11];
    ld.global.u32 %r6, [%rd11 + 4];
    setp.eq.u32 %p2, %r5, %r6;
    @%p2 bra DONE_BPTT;

    ld.param.u64 %rd2, [p_src_idx];
    ld.param.u64 %rd3, [p_peso_arista];
    ld.param.u64 %rd4, [p_salidas_prev];
    ld.param.u64 %rd5, [p_hist_valor];
    ld.param.u64 %rd6, [p_sesgo];
    ld.param.u64 %rd7, [p_peso_inh];
    ld.param.u64 %rd8, [p_err_futuro];
    ld.param.u64 %rd9, [p_err_anterior];
    ld.param.u32 %r9, [p_es_ultimo];
    ld.param.u32 %r10, [p_func_id];
    ld.param.f32 %f1, [p_objetivo];
    ld.param.f32 %f2, [p_lr];

    add.u64 %rd12, %rd5, %rd10;
    ld.global.f32 %f3, [%rd12]; // y

    setp.ne.u32 %p3, %r9, 0;
    sub.rn.f32 %f4, %f1, %f3;
    selp.f32 %f5, %f4, 0f00000000, %p3; // error_objetivo

    add.u64 %rd13, %rd8, %rd10;
    ld.global.f32 %f6, [%rd13]; // err_futuro[u]
    add.rn.f32 %f7, %f5, %f6;
    max.f32 %f7, %f7, 0fC0A00000; // -5.0
    min.f32 %f7, %f7, 0f40A00000; // +5.0

    // Derivada de activación
    setp.eq.u32 %p4, %r10, 0;
    @%p4 bra DER_SIG;
    setp.eq.u32 %p5, %r10, 1;
    @%p5 bra DER_RELU;
    setp.eq.u32 %p6, %r10, 2;
    @%p6 bra DER_TANH;
    mov.f32 %f8, 0f00000000;
    bra HAVE_DER;

DER_SIG:
    sub.rn.f32 %f9, 0f3F800000, %f3;
    mul.rn.f32 %f8, %f3, %f9;
    bra HAVE_DER;

DER_RELU:
    setp.gt.f32 %p7, %f3, 0f00000000;
    selp.f32 %f8, 0f3F800000, 0f00000000, %p7;
    bra HAVE_DER;

DER_TANH:
    mul.rn.f32 %f9, %f3, %f3;
    sub.rn.f32 %f8, 0f3F800000, %f9;

HAVE_DER:
    mul.rn.f32 %f10, %f7, %f8;  // delta
    mul.rn.f32 %f11, %f2, %f10; // lr * delta

    mov.u32 %r7, %r5;
LOOP_BPTT:
    setp.ge.u32 %p8, %r7, %r6;
    @%p8 bra END_LOOP_BPTT;

    mul.wide.u32 %rd14, %r7, 4;
    add.u64 %rd15, %rd2, %rd14;
    ld.global.u32 %r8, [%rd15]; // p_idx

    add.u64 %rd16, %rd3, %rd14;
    ld.global.f32 %f12, [%rd16]; // w

    mul.wide.u32 %rd17, %r8, 4;
    add.u64 %rd18, %rd4, %rd17;
    ld.global.f32 %f13, [%rd18]; // x = salidas_prev[p_idx]

    // Propagar error hacia p_idx con atomicAdd
    mul.rn.f32 %f14, %f10, %f12;
    add.u64 %rd19, %rd9, %rd17;
    atom.global.add.f32 %f15, [%rd19], %f14;

    // Actualizar peso de arista: w += lr * delta * x
    fma.rn.f32 %f16, %f11, %f13, %f12;
    st.global.f32 [%rd16], %f16;

    add.u32 %r7, %r7, 1;
    bra LOOP_BPTT;

END_LOOP_BPTT:
    // Actualizar sesgo
    add.u64 %rd14, %rd6, %rd10;
    ld.global.f32 %f17, [%rd14];
    add.rn.f32 %f17, %f17, %f11;
    st.global.f32 [%rd14], %f17;

    // Actualizar peso inherente con recorte [-0.05, 0.05]
    mul.rn.f32 %f18, %f11, %f3;
    max.f32 %f18, %f18, 0fBD4CCCCD;
    min.f32 %f18, %f18, 0f3D4CCCCD;
    add.u64 %rd15, %rd7, %rd10;
    ld.global.f32 %f19, [%rd15];
    add.rn.f32 %f19, %f19, %f18;
    st.global.f32 [%rd15], %f19;

DONE_BPTT:
    ret;
}

.visible .entry calcular_metricas_grafos(
    .param .u64 p_v_start,
    .param .u64 p_valor,
    .param .u64 p_energia_rec,
    .param .u64 p_mse_out,
    .param .u64 p_energia_out,
    .param .u64 p_perdida_e_out,
    .param .u32 p_num_grafos,
    .param .f32 p_objetivo
) {
    .reg .pred %p<4>;
    .reg .u32 %r<9>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<13>;

    ld.param.u32 %r1, [p_num_grafos];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra DONE_MET;

    ld.param.u64 %rd1, [p_v_start];
    ld.param.u64 %rd2, [p_valor];
    ld.param.u64 %rd3, [p_energia_rec];
    ld.param.u64 %rd4, [p_mse_out];
    ld.param.u64 %rd5, [p_energia_out];
    ld.param.u64 %rd6, [p_perdida_e_out];
    ld.param.f32 %f1, [p_objetivo];

    mul.wide.u32 %rd7, %r2, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.u32 %r5, [%rd8];
    ld.global.u32 %r6, [%rd8 + 4];
    sub.u32 %r7, %r6, %r5;

    setp.eq.u32 %p2, %r7, 0;
    @%p2 bra ZERO_MET;

    mov.f32 %f2, 0f00000000; // sum_mse
    mov.f32 %f3, 0f00000000; // sum_e
    mov.f32 %f4, 0f00000000; // sum_pe
    mov.u32 %r8, %r5;

LOOP_MET:
    setp.ge.u32 %p3, %r8, %r6;
    @%p3 bra END_LOOP_MET;

    mul.wide.u32 %rd9, %r8, 4;
    add.u64 %rd10, %rd2, %rd9;
    ld.global.f32 %f5, [%rd10]; // y

    add.u64 %rd11, %rd3, %rd9;
    ld.global.f32 %f6, [%rd11]; // energia_rec

    sub.rn.f32 %f7, %f1, %f5;
    mul.rn.f32 %f8, %f7, %f7;
    fma.rn.f32 %f2, %f8, 0f3F000000, %f2;

    add.rn.f32 %f3, %f3, %f5;

    sub.rn.f32 %f9, %f6, %f5;
    max.f32 %f9, %f9, 0f00000000;
    add.rn.f32 %f4, %f4, %f9;

    add.u32 %r8, %r8, 1;
    bra LOOP_MET;

END_LOOP_MET:
    cvt.rn.f32.u32 %f10, %r7;
    div.rn.f32 %f2, %f2, %f10;
    div.rn.f32 %f3, %f3, %f10;
    div.rn.f32 %f4, %f4, %f10;

    add.u64 %rd12, %rd4, %rd7;
    st.global.f32 [%rd12], %f2;
    add.u64 %rd12, %rd5, %rd7;
    st.global.f32 [%rd12], %f3;
    add.u64 %rd12, %rd6, %rd7;
    st.global.f32 [%rd12], %f4;
    bra DONE_MET;

ZERO_MET:
    add.u64 %rd12, %rd4, %rd7;
    st.global.f32 [%rd12], 0f00000000;
    add.u64 %rd12, %rd5, %rd7;
    st.global.f32 [%rd12], 0f00000000;
    add.u64 %rd12, %rd6, %rd7;
    st.global.f32 [%rd12], 0f00000000;

DONE_MET:
    ret;
}
"#;

struct ApiCuda {
    lib_handle: *mut c_void,
    cu_init: CuInitFn,
    cu_device_get_count: CuDeviceGetCountFn,
    cu_device_get: CuDeviceGetFn,
    cu_device_get_name: CuDeviceGetNameFn,
    cu_ctx_create: CuCtxCreateFn,
    cu_ctx_destroy: CuCtxDestroyFn,
    cu_module_load_data_ex: CuModuleLoadDataExFn,
    cu_module_unload: CuModuleUnloadFn,
    cu_module_get_function: CuModuleGetFunctionFn,
    cu_mem_alloc: CuMemAllocFn,
    cu_mem_free: CuMemFreeFn,
    cu_memcpy_htod: CuMemcpyHtoDFn,
    cu_memcpy_dtoh: CuMemcpyDtoHFn,
    cu_memset_d32: CuMemsetD32Fn,
    cu_launch_kernel: CuLaunchKernelFn,
    cu_ctx_synchronize: CuCtxSynchronizeFn,
}

impl ApiCuda {
    fn cargar() -> Result<Self, String> {
        unsafe {
            let nombre_lib = CString::new("libcuda.so.1").unwrap();
            let handle = dlopen(nombre_lib.as_ptr(), RTLD_LAZY);
            if handle.is_null() {
                return Err("No se encontró libcuda.so.1 en el sistema".to_string());
            }

            macro_rules! sym {
                ($name:expr, $ty:ty) => {{
                    let c = CString::new($name).unwrap();
                    let ptr = dlsym(handle, c.as_ptr());
                    if ptr.is_null() {
                        dlclose(handle);
                        return Err(format!("Falta símbolo CUDA '{}'", $name));
                    }
                    std::mem::transmute::<*mut c_void, $ty>(ptr)
                }};
            }

            Ok(ApiCuda {
                lib_handle: handle,
                cu_init: sym!("cuInit", CuInitFn),
                cu_device_get_count: sym!("cuDeviceGetCount", CuDeviceGetCountFn),
                cu_device_get: sym!("cuDeviceGet", CuDeviceGetFn),
                cu_device_get_name: sym!("cuDeviceGetName", CuDeviceGetNameFn),
                cu_ctx_create: sym!("cuCtxCreate_v2", CuCtxCreateFn),
                cu_ctx_destroy: sym!("cuCtxDestroy_v2", CuCtxDestroyFn),
                cu_module_load_data_ex: sym!("cuModuleLoadDataEx", CuModuleLoadDataExFn),
                cu_module_unload: sym!("cuModuleUnload", CuModuleUnloadFn),
                cu_module_get_function: sym!("cuModuleGetFunction", CuModuleGetFunctionFn),
                cu_mem_alloc: sym!("cuMemAlloc_v2", CuMemAllocFn),
                cu_mem_free: sym!("cuMemFree_v2", CuMemFreeFn),
                cu_memcpy_htod: sym!("cuMemcpyHtoD_v2", CuMemcpyHtoDFn),
                cu_memcpy_dtoh: sym!("cuMemcpyDtoH_v2", CuMemcpyDtoHFn),
                cu_memset_d32: sym!("cuMemsetD32_v2", CuMemsetD32Fn),
                cu_launch_kernel: sym!("cuLaunchKernel", CuLaunchKernelFn),
                cu_ctx_synchronize: sym!("cuCtxSynchronize", CuCtxSynchronizeFn),
            })
        }
    }
}

impl Drop for ApiCuda {
    fn drop(&mut self) {
        unsafe {
            if !self.lib_handle.is_null() {
                dlclose(self.lib_handle);
            }
        }
    }
}

/// Motor CUDA nativo que ejecuta la simulación RNN + BPTT simultáneamente sobre miles
/// de grafos en la GPU NVIDIA (ej. RTX 4060).
pub struct MotorGpuCuda {
    api: ApiCuda,
    ctx: *mut c_void,
    modulo: *mut c_void,
    fn_prep_salidas: *mut c_void,
    fn_forward: *mut c_void,
    fn_bptt: *mut c_void,
    fn_metricas: *mut c_void,
    pub nombre_gpu: String,
}

impl MotorGpuCuda {
    /// Detecta la GPU NVIDIA, crea el contexto CUDA y compila los kernels PTX en JIT.
    pub fn inicializar() -> Result<Self, String> {
        let api = ApiCuda::cargar()?;

        unsafe {
            check_cu((api.cu_init)(0), "cuInit")?;

            let mut count = 0i32;
            check_cu((api.cu_device_get_count)(&mut count), "cuDeviceGetCount")?;
            if count <= 0 {
                return Err("No hay GPUs NVIDIA CUDA disponibles".to_string());
            }

            let mut dev = 0i32;
            check_cu((api.cu_device_get)(&mut dev, 0), "cuDeviceGet")?;

            let mut nombre_buf = [0i8; 256];
            check_cu(
                (api.cu_device_get_name)(nombre_buf.as_mut_ptr(), 256, dev),
                "cuDeviceGetName",
            )?;
            let nombre_gpu = CStr::from_ptr(nombre_buf.as_ptr())
                .to_string_lossy()
                .into_owned();

            let mut ctx: *mut c_void = std::ptr::null_mut();
            check_cu((api.cu_ctx_create)(&mut ctx, 0, dev), "cuCtxCreate_v2")?;

            let ptx_c = CString::new(PTX_RNN_KERNELS).unwrap();
            let mut log_buf = vec![0u8; 4096];
            let mut log_size: usize = log_buf.len();
            let mut opciones = [CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES];
            let mut valores = [
                log_buf.as_mut_ptr() as *mut c_void,
                log_size as *mut c_void,
            ];

            let mut modulo: *mut c_void = std::ptr::null_mut();
            let rc_mod = (api.cu_module_load_data_ex)(
                &mut modulo,
                ptx_c.as_ptr() as *const c_void,
                2,
                opciones.as_mut_ptr(),
                valores.as_mut_ptr(),
            );
            if rc_mod != 0 {
                if let Some(ultimo) = log_buf.last_mut() {
                    *ultimo = 0;
                }
                let log_msg = CStr::from_ptr(log_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .into_owned();
                let _ = (api.cu_ctx_destroy)(ctx);
                log_size = log_msg.len();
                return Err(format!(
                    "Error JIT PTX (código {}, {} bytes): {}",
                    rc_mod, log_size, log_msg
                ));
            }

            let get_fn = |nombre: &str| -> Result<*mut c_void, String> {
                let c = CString::new(nombre).unwrap();
                let mut f: *mut c_void = std::ptr::null_mut();
                check_cu((api.cu_module_get_function)(&mut f, modulo, c.as_ptr()), nombre)?;
                Ok(f)
            };

            let cargar_funciones = || -> Result<(*mut c_void, *mut c_void, *mut c_void, *mut c_void), String> {
                let fn_prep_salidas = get_fn("prep_salidas")?;
                let fn_forward = get_fn("rnn_forward_step")?;
                let fn_bptt = get_fn("rnn_bptt_step")?;
                let fn_metricas = get_fn("calcular_metricas_grafos")?;
                Ok((fn_prep_salidas, fn_forward, fn_bptt, fn_metricas))
            };

            let (fn_prep_salidas, fn_forward, fn_bptt, fn_metricas) = match cargar_funciones() {
                Ok(fns) => fns,
                Err(e) => {
                    let _ = (api.cu_module_unload)(modulo);
                    let _ = (api.cu_ctx_destroy)(ctx);
                    return Err(e);
                }
            };

            Ok(MotorGpuCuda {
                api,
                ctx,
                modulo,
                fn_prep_salidas,
                fn_forward,
                fn_bptt,
                fn_metricas,
                nombre_gpu,
            })
        }
    }

    /// Ejecución híbrida CPU + GPU por lotes controlados:
    /// 1. Los hilos del procesador (ej. 12 hilos Ryzen 5 5600G) decodifican en paralelo los `.g6`.
    /// 2. Los grafos se dividen en lotes de `tamano_lote_gpu` (ej. 128 o 256 grafos simultáneos en la RTX 4060).
    /// 3. Cada lote recibe `duracion` completa (ej. 0.2 s) en la GPU, logrando miles de pasos reales por grafo
    ///    en vez de diluir los 0.2 s entre los 20,271 grafos a la vez.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluar_lote_hibrido(
        &self,
        tareas: &[TareaGrafo],
        num_hilos_cpu: usize,
        tamano_lote_gpu: usize,
        duracion: Duration,
        energia_inicial: f64,
        objetivo_esperado: f64,
        tasa_aprendizaje: f64,
        funcion: FuncionActivacion,
        peso_inh_inicial: f64,
        peso_top_inicial: f64,
    ) -> Result<(Vec<ResultadoPerdida>, Vec<String>), String> {
        let total_tareas = tareas.len();
        if total_tareas == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        let tam_lote = tamano_lote_gpu.max(1);
        let num_lotes = total_tareas.div_ceil(tam_lote);
        let mut todos_ok = Vec::with_capacity(total_tareas);
        let mut todos_err = Vec::new();

        for (idx_lote, chunk) in tareas.chunks(tam_lote).enumerate() {
            let (mut ok, mut err) = self.evaluar_sublote_gpu(
                chunk,
                num_hilos_cpu,
                duracion,
                energia_inicial,
                objetivo_esperado,
                tasa_aprendizaje,
                funcion,
                peso_inh_inicial,
                peso_top_inicial,
            )?;
            todos_ok.append(&mut ok);
            todos_err.append(&mut err);

            if num_lotes > 1 && ((idx_lote + 1) % 10 == 0 || idx_lote + 1 == num_lotes) {
                println!(
                    "  [RTX GPU] Lote {:>3}/{} completado ({}/{} grafos procesados)",
                    idx_lote + 1,
                    num_lotes,
                    todos_ok.len() + todos_err.len(),
                    total_tareas
                );
            }
        }

        Ok((todos_ok, todos_err))
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluar_sublote_gpu(
        &self,
        tareas: &[TareaGrafo],
        num_hilos_cpu: usize,
        duracion: Duration,
        energia_inicial: f64,
        objetivo_esperado: f64,
        tasa_aprendizaje: f64,
        funcion: FuncionActivacion,
        peso_inh_inicial: f64,
        peso_top_inicial: f64,
    ) -> Result<(Vec<ResultadoPerdida>, Vec<String>), String> {
        let total_tareas = tareas.len();
        if total_tareas == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        // Fase A (CPU multihilo): decodificación paralela de todos los códigos graph6
        let hilos = num_hilos_cpu.max(1).min(total_tareas);
        let siguiente = AtomicUsize::new(0);

        let decodificados_por_hilo: Vec<ResultadoDecodificacionHilo> = thread::scope(|scope| {
            let mut handles = Vec::with_capacity(hilos);
            for _ in 0..hilos {
                let idx_ref = &siguiente;
                handles.push(scope.spawn(move || {
                    let mut ok = Vec::new();
                    let mut err = Vec::new();
                    loop {
                        let i = idx_ref.fetch_add(1, Ordering::Relaxed);
                        if i >= total_tareas {
                            break;
                        }
                        match decodificar_graph6(&tareas[i].codigo_g6) {
                            Ok(d) => ok.push((i, d.num_vertices, d.aristas)),
                            Err(e) => err.push(format!(
                                "{} #{}: {}",
                                tareas[i].origen_archivo, tareas[i].indice_en_archivo, e
                            )),
                        }
                    }
                    (ok, err)
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("Hilo CPU de decodificación falló"))
                .collect()
        });

        let mut grafos_validos: Vec<GrafoDecodificado> = Vec::with_capacity(total_tareas);
        let mut errores = Vec::new();
        for (mut ok, mut err) in decodificados_por_hilo {
            grafos_validos.append(&mut ok);
            errores.append(&mut err);
        }
        grafos_validos.sort_unstable_by_key(|x| x.0);

        if grafos_validos.is_empty() {
            return Ok((Vec::new(), errores));
        }

        // Fase B (CPU): empaquetado compacto CSR de todos los grafos en un solo bloque para la GPU
        let num_grafos = grafos_validos.len();
        let mut v_start: Vec<u32> = Vec::with_capacity(num_grafos + 1);
        let mut total_neuronas: usize = 0;
        let mut total_aristas_dir: usize = 0;

        for (_, nv, aristas) in &grafos_validos {
            v_start.push(total_neuronas as u32);
            total_neuronas += *nv;
            total_aristas_dir += aristas.len() * 2;
        }
        v_start.push(total_neuronas as u32);

        if total_neuronas == 0 {
            return Ok((Vec::new(), errores));
        }

        let mut grados = vec![0u32; total_neuronas];
        for (g_idx, (_, _, aristas)) in grafos_validos.iter().enumerate() {
            let base = v_start[g_idx] as usize;
            for &(u, v) in aristas {
                grados[base + u] += 1;
                grados[base + v] += 1;
            }
        }

        let mut row_ptr: Vec<u32> = Vec::with_capacity(total_neuronas + 1);
        let mut acum = 0u32;
        for &gr in &grados {
            row_ptr.push(acum);
            acum += gr;
        }
        row_ptr.push(acum);

        let mut cursor = row_ptr[..total_neuronas].to_vec();
        let mut src_idx = vec![0u32; total_aristas_dir.max(1)];
        for (g_idx, (_, _, aristas)) in grafos_validos.iter().enumerate() {
            let base = v_start[g_idx] as usize;
            for &(u, v) in aristas {
                let gu = (base + u) as u32;
                let gv = (base + v) as u32;
                let pos_u = cursor[base + u] as usize;
                src_idx[pos_u] = gv;
                cursor[base + u] += 1;

                let pos_v = cursor[base + v] as usize;
                src_idx[pos_v] = gu;
                cursor[base + v] += 1;
            }
        }

        let mut h_valor = vec![0.0f32; total_neuronas];
        for g_idx in 0..num_grafos {
            let start = v_start[g_idx] as usize;
            let end = v_start[g_idx + 1] as usize;
            if end > start {
                h_valor[start] = energia_inicial as f32;
            }
        }
        let h_sesgo = vec![0.0f32; total_neuronas];
        let h_peso_inh = vec![peso_inh_inicial as f32; total_neuronas];
        let h_peso_arista = vec![peso_top_inicial as f32; total_aristas_dir.max(1)];

        // Fase C (GPU RTX 4060): subir buffers, correr RNN + BPTT durante `duracion` y muestrear MSE(t)
        let func_id: u32 = match funcion {
            FuncionActivacion::Sigmoide => 0,
            FuncionActivacion::Relu => 1,
            FuncionActivacion::Tanh => 2,
            FuncionActivacion::Escalon => 3,
        };

        let mut allocs: Vec<u64> = Vec::new();
        let alloc_bytes = |allocs: &mut Vec<u64>, bytes: usize| -> Result<u64, String> {
            let mut ptr = 0u64;
            unsafe {
                check_cu((self.api.cu_mem_alloc)(&mut ptr, bytes.max(4)), "cuMemAlloc")?;
            }
            allocs.push(ptr);
            Ok(ptr)
        };

        let res_gpu = (|| -> Result<Vec<ResultadoPerdida>, String> {
            let d_v_start = alloc_bytes(&mut allocs, v_start.len() * 4)?;
            let d_row_ptr = alloc_bytes(&mut allocs, row_ptr.len() * 4)?;
            let d_src_idx = alloc_bytes(&mut allocs, src_idx.len() * 4)?;
            let d_peso_arista = alloc_bytes(&mut allocs, h_peso_arista.len() * 4)?;
            let d_valor = alloc_bytes(&mut allocs, total_neuronas * 4)?;
            let d_sesgo = alloc_bytes(&mut allocs, total_neuronas * 4)?;
            let d_peso_inh = alloc_bytes(&mut allocs, total_neuronas * 4)?;
            let d_energia_rec = alloc_bytes(&mut allocs, total_neuronas * 4)?;
            let d_hist_valor = alloc_bytes(&mut allocs, VENTANA_BPTT * total_neuronas * 4)?;
            let d_hist_salida = alloc_bytes(&mut allocs, VENTANA_BPTT * total_neuronas * 4)?;
            let mut d_err_futuro = alloc_bytes(&mut allocs, total_neuronas * 4)?;
            let mut d_err_anterior = alloc_bytes(&mut allocs, total_neuronas * 4)?;
            let d_mse_out = alloc_bytes(&mut allocs, num_grafos * 4)?;
            let d_energia_out = alloc_bytes(&mut allocs, num_grafos * 4)?;
            let d_perdida_e_out = alloc_bytes(&mut allocs, num_grafos * 4)?;

            unsafe {
                check_cu(
                    (self.api.cu_memcpy_htod)(d_v_start, v_start.as_ptr() as *const c_void, v_start.len() * 4),
                    "htod v_start",
                )?;
                check_cu(
                    (self.api.cu_memcpy_htod)(d_row_ptr, row_ptr.as_ptr() as *const c_void, row_ptr.len() * 4),
                    "htod row_ptr",
                )?;
                check_cu(
                    (self.api.cu_memcpy_htod)(d_src_idx, src_idx.as_ptr() as *const c_void, src_idx.len() * 4),
                    "htod src_idx",
                )?;
                check_cu(
                    (self.api.cu_memcpy_htod)(d_peso_arista, h_peso_arista.as_ptr() as *const c_void, h_peso_arista.len() * 4),
                    "htod peso_arista",
                )?;
                check_cu(
                    (self.api.cu_memcpy_htod)(d_valor, h_valor.as_ptr() as *const c_void, total_neuronas * 4),
                    "htod valor",
                )?;
                check_cu(
                    (self.api.cu_memcpy_htod)(d_sesgo, h_sesgo.as_ptr() as *const c_void, total_neuronas * 4),
                    "htod sesgo",
                )?;
                check_cu(
                    (self.api.cu_memcpy_htod)(d_peso_inh, h_peso_inh.as_ptr() as *const c_void, total_neuronas * 4),
                    "htod peso_inh",
                )?;
            }

            let block_size = 256u32;
            let grid_neuronas = (total_neuronas as u32).div_ceil(block_size);
            let grid_grafos = (num_grafos as u32).div_ceil(block_size);
            let n_u32 = total_neuronas as u32;
            let ng_u32 = num_grafos as u32;
            let obj_f32 = objetivo_esperado as f32;
            let lr_f32 = tasa_aprendizaje as f32;

            let mut h_mse = vec![0.0f32; num_grafos];
            let mut h_energia = vec![0.0f32; num_grafos];
            let mut h_perdida_e = vec![0.0f32; num_grafos];

            let mut mse_inicial = vec![0.0f64; num_grafos];
            let mut energia_inicial_v = vec![0.0f64; num_grafos];
            let mut curvas: Vec<Vec<PuntoTemporalPerdida>> =
                vec![Vec::with_capacity(8); num_grafos];

            let inicio_gpu = Instant::now();
            let intervalo_muestreo = duracion / 5;
            let mut proximo_muestreo = intervalo_muestreo;
            let mut pasos_totales = 0usize;
            let mut ventanas_bptt = 0usize;

            let muestrear_metricas = |h_mse: &mut [f32],
                                      h_energia: &mut [f32],
                                      h_perdida_e: &mut [f32]|
             -> Result<(), String> {
                unsafe {
                    let mut p0 = d_v_start;
                    let mut p1 = d_valor;
                    let mut p2 = d_energia_rec;
                    let mut p3 = d_mse_out;
                    let mut p4 = d_energia_out;
                    let mut p5 = d_perdida_e_out;
                    let mut p6 = ng_u32;
                    let mut p7 = obj_f32;
                    let mut params = [
                        &mut p0 as *mut _ as *mut c_void,
                        &mut p1 as *mut _ as *mut c_void,
                        &mut p2 as *mut _ as *mut c_void,
                        &mut p3 as *mut _ as *mut c_void,
                        &mut p4 as *mut _ as *mut c_void,
                        &mut p5 as *mut _ as *mut c_void,
                        &mut p6 as *mut _ as *mut c_void,
                        &mut p7 as *mut _ as *mut c_void,
                    ];
                    check_cu(
                        (self.api.cu_launch_kernel)(
                            self.fn_metricas,
                            grid_grafos,
                            1,
                            1,
                            block_size,
                            1,
                            1,
                            0,
                            std::ptr::null_mut(),
                            params.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ),
                        "launch calcular_metricas_grafos",
                    )?;
                    check_cu((self.api.cu_ctx_synchronize)(), "sync metricas")?;
                    check_cu(
                        (self.api.cu_memcpy_dtoh)(h_mse.as_mut_ptr() as *mut c_void, d_mse_out, num_grafos * 4),
                        "dtoh mse",
                    )?;
                    check_cu(
                        (self.api.cu_memcpy_dtoh)(h_energia.as_mut_ptr() as *mut c_void, d_energia_out, num_grafos * 4),
                        "dtoh energia",
                    )?;
                    check_cu(
                        (self.api.cu_memcpy_dtoh)(h_perdida_e.as_mut_ptr() as *mut c_void, d_perdida_e_out, num_grafos * 4),
                        "dtoh perdida_e",
                    )?;
                }
                Ok(())
            };

            loop {
                if ventanas_bptt > 0 && inicio_gpu.elapsed() >= duracion {
                    break;
                }

                // 1. 5 pasos forward en GPU (1 hilo CUDA por neurona)
                for t in 0..VENTANA_BPTT {
                    let offset_bytes = (t * total_neuronas * 4) as u64;
                    let d_hs_t = d_hist_salida + offset_bytes;
                    let d_hv_t = d_hist_valor + offset_bytes;

                    unsafe {
                        let mut a0 = d_valor;
                        let mut a1 = d_peso_inh;
                        let mut a2 = d_hs_t;
                        let mut a3 = n_u32;
                        let mut params_prep = [
                            &mut a0 as *mut _ as *mut c_void,
                            &mut a1 as *mut _ as *mut c_void,
                            &mut a2 as *mut _ as *mut c_void,
                            &mut a3 as *mut _ as *mut c_void,
                        ];
                        check_cu(
                            (self.api.cu_launch_kernel)(
                                self.fn_prep_salidas,
                                grid_neuronas,
                                1,
                                1,
                                block_size,
                                1,
                                1,
                                0,
                                std::ptr::null_mut(),
                                params_prep.as_mut_ptr(),
                                std::ptr::null_mut(),
                            ),
                            "launch prep_salidas",
                        )?;

                        let mut b0 = d_row_ptr;
                        let mut b1 = d_src_idx;
                        let mut b2 = d_peso_arista;
                        let mut b3 = d_hs_t;
                        let mut b4 = d_valor;
                        let mut b5 = d_sesgo;
                        let mut b6 = d_hv_t;
                        let mut b7 = d_energia_rec;
                        let mut b8 = n_u32;
                        let mut b9 = func_id;
                        let mut params_fwd = [
                            &mut b0 as *mut _ as *mut c_void,
                            &mut b1 as *mut _ as *mut c_void,
                            &mut b2 as *mut _ as *mut c_void,
                            &mut b3 as *mut _ as *mut c_void,
                            &mut b4 as *mut _ as *mut c_void,
                            &mut b5 as *mut _ as *mut c_void,
                            &mut b6 as *mut _ as *mut c_void,
                            &mut b7 as *mut _ as *mut c_void,
                            &mut b8 as *mut _ as *mut c_void,
                            &mut b9 as *mut _ as *mut c_void,
                        ];
                        check_cu(
                            (self.api.cu_launch_kernel)(
                                self.fn_forward,
                                grid_neuronas,
                                1,
                                1,
                                block_size,
                                1,
                                1,
                                0,
                                std::ptr::null_mut(),
                                params_fwd.as_mut_ptr(),
                                std::ptr::null_mut(),
                            ),
                            "launch rnn_forward_step",
                        )?;
                    }
                    pasos_totales += 1;
                }

                // En la primera ventana capturamos el estado inicial (t ≈ 0 ms)
                if ventanas_bptt == 0 {
                    muestrear_metricas(&mut h_mse, &mut h_energia, &mut h_perdida_e)?;
                    let t_ms = inicio_gpu.elapsed().as_secs_f64() * 1000.0;
                    for g in 0..num_grafos {
                        mse_inicial[g] = h_mse[g] as f64;
                        energia_inicial_v[g] = h_energia[g] as f64;
                        curvas[g].push(PuntoTemporalPerdida {
                            tiempo_ms: t_ms,
                            pasos: pasos_totales,
                            mse: h_mse[g] as f64,
                            energia_media: h_energia[g] as f64,
                        });
                    }
                }

                // 2. Retropropagación BPTT en reversa (t = 4..=0)
                unsafe {
                    check_cu(
                        (self.api.cu_memset_d32)(d_err_futuro, 0, total_neuronas),
                        "memset err_futuro",
                    )?;
                }

                for t in (0..VENTANA_BPTT).rev() {
                    let offset_bytes = (t * total_neuronas * 4) as u64;
                    let d_hs_t = d_hist_salida + offset_bytes;
                    let d_hv_t = d_hist_valor + offset_bytes;
                    let es_ultimo: u32 = if t == VENTANA_BPTT - 1 { 1 } else { 0 };

                    unsafe {
                        check_cu(
                            (self.api.cu_memset_d32)(d_err_anterior, 0, total_neuronas),
                            "memset err_anterior",
                        )?;

                        let mut c0 = d_row_ptr;
                        let mut c1 = d_src_idx;
                        let mut c2 = d_peso_arista;
                        let mut c3 = d_hs_t;
                        let mut c4 = d_hv_t;
                        let mut c5 = d_sesgo;
                        let mut c6 = d_peso_inh;
                        let mut c7 = d_err_futuro;
                        let mut c8 = d_err_anterior;
                        let mut c9 = n_u32;
                        let mut c10 = es_ultimo;
                        let mut c11 = func_id;
                        let mut c12 = obj_f32;
                        let mut c13 = lr_f32;
                        let mut params_bptt = [
                            &mut c0 as *mut _ as *mut c_void,
                            &mut c1 as *mut _ as *mut c_void,
                            &mut c2 as *mut _ as *mut c_void,
                            &mut c3 as *mut _ as *mut c_void,
                            &mut c4 as *mut _ as *mut c_void,
                            &mut c5 as *mut _ as *mut c_void,
                            &mut c6 as *mut _ as *mut c_void,
                            &mut c7 as *mut _ as *mut c_void,
                            &mut c8 as *mut _ as *mut c_void,
                            &mut c9 as *mut _ as *mut c_void,
                            &mut c10 as *mut _ as *mut c_void,
                            &mut c11 as *mut _ as *mut c_void,
                            &mut c12 as *mut _ as *mut c_void,
                            &mut c13 as *mut _ as *mut c_void,
                        ];
                        check_cu(
                            (self.api.cu_launch_kernel)(
                                self.fn_bptt,
                                grid_neuronas,
                                1,
                                1,
                                block_size,
                                1,
                                1,
                                0,
                                std::ptr::null_mut(),
                                params_bptt.as_mut_ptr(),
                                std::ptr::null_mut(),
                            ),
                            "launch rnn_bptt_step",
                        )?;
                    }
                    std::mem::swap(&mut d_err_futuro, &mut d_err_anterior);
                }

                ventanas_bptt += 1;

                // Sincronizamos cada pocas ventanas para medir el reloj real con precisión
                if ventanas_bptt.is_multiple_of(4) {
                    unsafe {
                        check_cu((self.api.cu_ctx_synchronize)(), "sync ventana")?;
                    }
                    let transcurrido = inicio_gpu.elapsed();
                    if !intervalo_muestreo.is_zero() && transcurrido >= proximo_muestreo {
                        muestrear_metricas(&mut h_mse, &mut h_energia, &mut h_perdida_e)?;
                        let t_ms = transcurrido.as_secs_f64() * 1000.0;
                        for g in 0..num_grafos {
                            curvas[g].push(PuntoTemporalPerdida {
                                tiempo_ms: t_ms,
                                pasos: pasos_totales,
                                mse: h_mse[g] as f64,
                                energia_media: h_energia[g] as f64,
                            });
                        }
                        while proximo_muestreo <= transcurrido {
                            proximo_muestreo += intervalo_muestreo;
                        }
                    }
                }
            }

            // Muestreo final al completar el tiempo delimitado
            muestrear_metricas(&mut h_mse, &mut h_energia, &mut h_perdida_e)?;
            let tiempo_final_ms = inicio_gpu.elapsed().as_secs_f64() * 1000.0;

            let mut resultados = Vec::with_capacity(num_grafos);
            for (g_idx, &(tarea_idx, num_neuronas, ref aristas)) in
                grafos_validos.iter().enumerate()
            {
                let tarea = &tareas[tarea_idx];
                let mse_f = h_mse[g_idx] as f64;
                let e_f = h_energia[g_idx] as f64;
                let pe_f = h_perdida_e[g_idx] as f64;

                if curvas[g_idx]
                    .last()
                    .map(|p| p.pasos != pasos_totales)
                    .unwrap_or(true)
                {
                    curvas[g_idx].push(PuntoTemporalPerdida {
                        tiempo_ms: tiempo_final_ms,
                        pasos: pasos_totales,
                        mse: mse_f,
                        energia_media: e_f,
                    });
                }

                resultados.push(ResultadoPerdida {
                    origen_archivo: tarea.origen_archivo.clone(),
                    indice_en_archivo: tarea.indice_en_archivo,
                    codigo_g6: tarea.codigo_g6.clone(),
                    num_neuronas,
                    num_aristas: aristas.len(),
                    pasos_rnn: pasos_totales,
                    ventanas_bptt,
                    tiempo_ms: tiempo_final_ms,
                    mse_inicial: mse_inicial[g_idx],
                    mse_final: mse_f,
                    mejora_mse: mse_inicial[g_idx] - mse_f,
                    energia_media_inicial: energia_inicial_v[g_idx],
                    energia_media_final: e_f,
                    perdida_energia_media: pe_f,
                    curva_temporal: std::mem::take(&mut curvas[g_idx]),
                });
            }

            Ok(resultados)
        })();

        // Liberamos siempre toda la VRAM reservada
        unsafe {
            for ptr in allocs {
                let _ = (self.api.cu_mem_free)(ptr);
            }
        }

        res_gpu.map(|r| (r, errores))
    }
}

impl Drop for MotorGpuCuda {
    fn drop(&mut self) {
        unsafe {
            if !self.modulo.is_null() {
                let _ = (self.api.cu_module_unload)(self.modulo);
            }
            if !self.ctx.is_null() {
                let _ = (self.api.cu_ctx_destroy)(self.ctx);
            }
        }
    }
}

fn check_cu(code: i32, op: &str) -> Result<(), String> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("Error CUDA en '{}': código {}", op, code))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_rtx_ejecuta_y_converge_si_disponible() {
        let motor = match MotorGpuCuda::inicializar() {
            Ok(m) => m,
            Err(_) => return, // En entornos sin GPU NVIDIA, pasa sin fallar
        };

        let tareas = vec![
            TareaGrafo {
                origen_archivo: "test".to_string(),
                indice_en_archivo: 1,
                codigo_g6: "IheA@GUAo".to_string(), // Petersen
            },
            TareaGrafo {
                origen_archivo: "test".to_string(),
                indice_en_archivo: 2,
                codigo_g6: "DqK".to_string(), // C5
            },
            TareaGrafo {
                origen_archivo: "test".to_string(),
                indice_en_archivo: 3,
                codigo_g6: "D??".to_string(), // 5 vértices sin aristas (debe perder mucha info)
            },
        ];

        let (resultados, errores) = motor
            .evaluar_lote_hibrido(
                &tareas,
                4,
                16,
                Duration::from_millis(100),
                1.0,
                0.85,
                0.05,
                FuncionActivacion::Sigmoide,
                1.0,
                1.0,
            )
            .expect("Ejecución GPU exitosa");

        assert!(errores.is_empty());
        assert_eq!(resultados.len(), 3);
        // Petersen y C5 deben converger mucho mejor que el grafo sin aristas
        assert!(resultados[0].mse_final < resultados[2].mse_final);
        assert!(resultados[1].mse_final < resultados[2].mse_final);
        assert!(resultados[0].pasos_rnn > 0);
        assert!(!resultados[0].curva_temporal.is_empty());
    }
}
