/*
 * 基本解展开的 CUDA 前向与一阶反传，支持双精度及混合精度点对计算。
 *
 * Python 入口：utils/cuda_field.py::_CudaField，通过 CuPy RawKernel 编译并启动。
 * 本文件只将给定系数/中心映射为势与法向导，并计算上游梯度的向量-雅可比乘积。
 * Adam、G、损失权重及源点区域检查分别在 Python 模型与训练流程中完成。
 *
 * 记号与数学：
 *   d=x_i-z_j，raw=|d|，r=max(raw,1e-14)，q=d·n_i；
 *   U=exp(-k*r)/(4*pi*r)，b=-U*(k+1/r)/r；
 *   phi_i=sum_j c_j*U，flux_i=sum_j c_j*b*q。
 *   k=0 为内部反应势的 Laplace 基，k>0 为外部总势的 Yukawa 基。
 *   flux 仅为法向导，介电常数与界面正负号由 Python _Interface 处理。
 *
 * 内存布局（张量均为连续 double，尺寸参数为 int）：
 *   x/n:[T,3]，z:[M,3]，c:[M]，M=sources；
 *   gp/gf:[T]，分别是 dL/dphi、dL/dflux。
 *   可选法向、上游梯度、点对缓存及梯度输出用空指针表示未启用。
 *   T 是本次 launch 的点块长度。Python 传入点块起始地址，i 因而是局部编号。
 *
 * 两级归约：
 *   前向 grid=(ceil(M/128),T)，block=(128,)：
 *     每 block 对一个配点的至多 128 个源求和，
 *     输出 [T,ceil(M/128)] 部分和，Python 再沿源块维求和。
 *   反向 grid=(ceil(M/128),ceil(T/32))，block=(128,)：
 *     每线程负责一个源，顺序累加至多 32 个配点，
 *     输出 [ceil(T/32),M] 或 [ceil(T/32),M,3] 部分梯度，
 *     Python 再沿 32点组维求和，并累加不同点块。
 *   各线程/block 写不同元素，不需要浮点 atomicAdd。
 *
 * 可选点对缓存：
 *   inv_cache:[T,M]，绝对值为 1/r；负号表示 raw<1e-14，径向 clamp 导数为零。
 *   Laplace 可由 inv 重建 U；Yukawa 还需保存 u_cache，以省去反传中的 exp。
 *   不使用缓存时反传重算距离和核，避免所有点对长期驻留显存。
 *   缓存是否分配由 Python 按预算决定，内核不动态分配全局数组。
 */

// 1/(4*pi)，与 Python 基函数归一化定义一致。
#ifdef PB_MIXED_PAIRS
using pair_real = float;
#else
using pair_real = double;
#endif
constexpr pair_real INV_4PI = pair_real(0.079577471545947667884441881686257);

// 张量接口和跨块归约用 double；训练可以用 float 计算点对及其块内部分和。
__device__ inline void radial_kernel(pair_real dx, pair_real dy, pair_real dz, pair_real k,
                                     pair_real &inv, pair_real &u, bool &active) {
#ifdef PB_MIXED_PAIRS
    float d2 = dx*dx + dy*dy + dz*dz;
    active = d2 >= 1e-28f;
    inv = rsqrtf(fmaxf(d2,1e-28f));
    u = INV_4PI * inv * (k == 0 ? 1.f : __expf(-k/inv));
#else
    pair_real raw = sqrt(dx*dx + dy*dy + dz*dz);
    active = raw >= pair_real(1e-14);
    pair_real r = active ? raw : pair_real(1e-14);
    inv = pair_real(1) / r;
    u = INV_4PI * inv * (k == 0 ? pair_real(1) : exp(-k*r));
#endif
}

// extern "C" 固定导出符号名，Python 才能按 "field_forward" 找到内核。
// phi/flux 在本函数中指向部分和数组，而不是最终的一维输出。
extern "C" __global__ void field_forward(
    const double* x, const double* n, const double* z, const double* c,
    int sources, double k, double* phi, double* flux, double* inv_cache, double* u_cache)
{
    // i 为配点编号；lane 是块内线程号 0..127，不是仅 warp 内的 0..31；
    // j 为该线程负责的全局源编号。
    int i = blockIdx.y, lane = threadIdx.x, j = blockIdx.x * blockDim.x + lane;
    // 最后一个源块可能不足 128 个源；越界线程贡献为零，但仍须参加归约与同步。
    pair_real potential = 0., normal = 0.;
    if (j < sources) {
        // 差向量仅保存在寄存器中，不构造全局 [T,M,3] 点对坐标数组。
        pair_real dx = x[3*i] - z[3*j], dy = x[3*i+1] - z[3*j+1], dz = x[3*i+2] - z[3*j+2];
        pair_real inv, u;
        bool active;
        radial_kernel(dx,dy,dz,pair_real(k),inv,u,active);
        // size_t 避免大点对数组索引 i*M+j 发生普通 int 乘法溢出。
        // 缓存负号仅表示 clamp 标志；计算核时 inv 仍取正数。
        if (inv_cache) inv_cache[(size_t)i*sources+j] = active ? inv : -inv;
        if (u_cache) u_cache[(size_t)i*sources+j] = u;
        // u_cache 不含 c_j；只有场的贡献在这里乘入系数。
        potential = pair_real(c[j]) * u;
        // 只求边界势时 n=NULL；n 非空时 Python 也同时提供 flux 输出。
        if (n) {
            pair_real q = dx*pair_real(n[3*i]) + dy*pair_real(n[3*i+1]) + dz*pair_real(n[3*i+2]);
            normal = -potential * ((pair_real(k)+inv) * inv * q);
        }
    }
    // 128 线程对应四个 warp。共享数组长度和下方合并式要求 blockDim.x=128。
    // 先做各 warp 内的 shuffle 求和，再由一个线程合并四份结果。
    __shared__ double part_phi[4], part_flux[4];
    // 越界源线程没有提前 return，所有 32 个线程都参加，故 full warp mask 有效。
    for (int offset = 16; offset; offset /= 2) {
        potential += __shfl_down_sync(0xffffffff, potential, offset);
        if (n) normal += __shfl_down_sync(0xffffffff, normal, offset);
    }
    // lane&31 是 warp 内线程号；每个 warp 的线程 0 写它自己的共享槽。
    if ((lane & 31) == 0) {
        part_phi[lane/32] = potential;
        if (n) part_flux[lane/32] = normal;
    }
    // 四个 warp 全部完成写入后，线程 0 才能安全读取它们的部分和。
    __syncthreads();
    // 每个 block 的结果写到 [i,source_block]，不同 block 不会写同一地址。
    if (lane == 0) {
        int out = i * gridDim.x + blockIdx.x;
        phi[out] = (part_phi[0]+part_phi[1]) + (part_phi[2]+part_phi[3]);
        if (n) flux[out] = (part_flux[0]+part_flux[1]) + (part_flux[2]+part_flux[3]);
    }
}

/*
 * 反传公式（gp/gf 已含损失权重、跳量符号及介电常数）：
 *   dc_j=sum_i (gp_i*U+gf_i*b*q)；
 *   t=b'(r)/r=U*(k*k+3*k/r+3/(r*r))/(r*r)；
 *   dz_j=-c_j*sum_i [(gp_i*b+gf_i*t*q)*d+gf_i*b*n_i]。
 *
 * 因为 d=x-z，r=|d| 和 q=d·n 对源坐标的导数分别为 -d/r、-n；
 * 因此不能直接套用对配点 x 求导的正号。
 * raw<1e-14 时径向导数为零，但显式 q 对源坐标的 -n 导数仍保留。
 * 只输出系数 c 和中心 z 的梯度，不输出配点、法向或 k 的梯度。
 */
extern "C" __global__ void field_backward(
    const double* x, const double* n, const double* z, const double* c,
    const double* gp, const double* gf, int points, int sources, double k,
    double* coeff_grad, double* center_grad, const double* inv_cache, const double* u_cache)
{
    // 这里不做 warp shuffle 或块内同步，越界源线程可以直接 return。
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= sources) return;
    // 寄存器累计当前源、当前 32点组的部分梯度，避免逐点向全局数组原子相加。
    pair_real dc = 0., gx = 0., gy = 0., gz = 0.;
    // 最后一组可能少于 32 点；每线程在组内顺序遍历配点。
    for (int i = 32*blockIdx.y; i < min(points, int(32*(blockIdx.y+1))); ++i) {
        // 差向量仅保存在寄存器中，不构造全局 [T,M,3] 点对坐标数组。
        pair_real dx = x[3*i] - z[3*j], dy = x[3*i+1] - z[3*j+1], dz = x[3*i+2] - z[3*j+2];
        pair_real inv, u;
        bool active;
        // 优先使用前向缓存及其 clamp 标志，避免重算 sqrt/exp。
        if (inv_cache) {
            double value = inv_cache[(size_t)i*sources+j];
            inv = fabs(value);
            active = value > 0.;
            // Python 保证 k!=0 的缓存路径同时提供 U；
            // 只有 Laplace 可以在没有 u_cache 时由 INV_4PI*inv 直接重建。
            u = u_cache ? u_cache[(size_t)i*sources+j] : INV_4PI * inv;
        } else {
            // 没有点对缓存，按前向公式逐对重算，临时数值只放在寄存器中。
            radial_kernel(dx,dy,dz,pair_real(k),inv,u,active);
        }
        pair_real b = -u*(pair_real(k)+inv)*inv;
        // radial 合并所有沿差向量 d 的标量项，沿法向 n 的项单独处理。
        pair_real radial = gp ? pair_real(gp[i])*b : pair_real(0);
        // 冻结系数时 coeff_grad=NULL；未使用势输出时 gp=NULL。
        if (coeff_grad && gp) dc += pair_real(gp[i])*u;
        // gf 非空表示前向返回的法向导参与了损失，此时 n 也必须非空。
        if (gf) {
            pair_real nx = n[3*i], ny = n[3*i+1], nz = n[3*i+2];
            pair_real q = dx*nx + dy*ny + dz*nz;
            if (coeff_grad) dc += pair_real(gf[i])*b*q;
            // 只在需要中心梯度时增加 t*q 项；在本点组结束后再统一乘 c_j。
            if (center_grad) {
                pair_real kk = pair_real(k);
                if (active)
                    radial += pair_real(gf[i])*q*u*(kk*kk + pair_real(3)*kk*inv + pair_real(3)*inv*inv)*inv*inv;
                // -gf*b*n 项：即使 r 被 clamp，这个显式 q 导数也必须保留。
                gx -= pair_real(gf[i])*b*nx;
                gy -= pair_real(gf[i])*b*ny;
                gz -= pair_real(gf[i])*b*nz;
            }
        }
        // -(gp*b+gf*t*q)*d 项：只有真实距离 raw>=1e-14 时才累加径向贡献。
        if (center_grad && active) {
            gx -= radial*dx;
            gy -= radial*dy;
            gz -= radial*dz;
        }
    }
    // 每个 [point_group,source] 元素只由一个线程写；Python 再沿 point_group 归约。
    int out = blockIdx.y * sources + j;
    if (coeff_grad) coeff_grad[out] = dc;
    // dc 不再乘 c_j；中心梯度各项都带 c_j，因此在组内求和后统一乘。
    // 三坐标按 [point_group,source,axis] 的连续 C 行序写出。
    if (center_grad) {
        center_grad[3*out] = c[j]*gx;
        center_grad[3*out+1] = c[j]*gy;
        center_grad[3*out+2] = c[j]*gz;
    }
}
