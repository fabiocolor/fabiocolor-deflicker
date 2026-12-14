// The Windows plugin links the OpenCL engine next to the CUDA engine, which
// shares its C interface, so the plugin build gives the OpenCL engine distinct
// names (fcd_cl_*). The standalone library keeps the fcd_engine_* names.
// Include before opencl_engine.h (or opencl_engine.cpp); include again with
// FCD_OPENCL_NAMES_END defined to restore the shared names. No include guard.
#ifndef FCD_OPENCL_NAMES_END
#define FcdEngine FcdClEngine
#define FcdRenderRequest FcdClRenderRequest
#define FcdHostImage FcdClHostImage
#define fcd_engine_create fcd_cl_engine_create
#define fcd_engine_destroy fcd_cl_engine_destroy
#define fcd_engine_identity fcd_cl_engine_identity
#define fcd_engine_clear fcd_cl_engine_clear
#define fcd_engine_trim fcd_cl_engine_trim
#define fcd_engine_render fcd_cl_engine_render
#define fcd_engine_dense_flow fcd_cl_engine_dense_flow
#define fcd_engine_gaussian fcd_cl_engine_gaussian
#define fcd_engine_stats fcd_cl_engine_stats
#define fcd_engine_render_host_opencl fcd_cl_engine_render_host_opencl
#define fcd_engine_test_host_opencl fcd_cl_engine_test_host_opencl
#else
#undef FcdEngine
#undef FcdRenderRequest
#undef FcdHostImage
#undef fcd_engine_create
#undef fcd_engine_destroy
#undef fcd_engine_identity
#undef fcd_engine_clear
#undef fcd_engine_trim
#undef fcd_engine_render
#undef fcd_engine_dense_flow
#undef fcd_engine_gaussian
#undef fcd_engine_stats
#undef fcd_engine_render_host_opencl
#undef fcd_engine_test_host_opencl
#undef FCD_OPENCL_NAMES_END
#endif
