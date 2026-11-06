# Ex5 连续 Volterra 伪谱：冻结的 Float64 默认版本

核 `K(x,y)=-im*besselj(1,2*(x-y)+x*y)`，`-1<=y<=x<=1`。
计算标准无权 L2([-1,1]) 上原始算子的 `rho(z)=1/norm((zI-V)^(-1))`，`operator_scale=1.0`。
历史文件名中的 schur 保留作兼容；默认计算不使用固定方阵 Schur/SVD。

**2026-11-06 起，默认采用已验证的纯 Float64 方案：主网格 + h/8 局部网格 + 低层 h/32 带区。**
默认等值层为 **10^-1 至 10^-13**，颜色条为 **[-13,-1]**。默认计算及 Julia/MATLAB 绘图不调用 BigFloat，也不使用高精度补算数据或上界。

## 默认运行、快速验证与独立绘图

从仓库根目录运行：

```powershell
# 从核开始完整计算，不读取已有 CSV 或高精度数据
julia --compiled-modules=existing --project=. examples/ex5_psespectra/ex5_volterra_schur_besselj1.jl

# 复用已冻结的纯 Float64 数据，生成正式数据及 Julia 图片
julia --compiled-modules=existing --project=. examples/ex5_psespectra/ex5_volterra_schur_besselj1.jl --reuse-frozen

# 小网格执行同一完整采样流程，不写正式输出
julia --compiled-modules=existing --project=. examples/ex5_psespectra/ex5_volterra_schur_besselj1.jl --quick

# 另核对全尺寸选区、共享点、边界和冻结哈希，不重跑大网格
julia --compiled-modules=existing --project=. examples/ex5_psespectra/ex5_volterra_schur_besselj1.jl --validate

# 两个入口均只读取正式 Float64 CSV
julia --compiled-modules=existing --project=. examples/ex5_psespectra/ex5_volterra_schur_besselj1.jl --plot-only
matlab -batch "run('examples/ex5_psespectra/ex5_plot.m')"
```

本机沙箱使用 `--compiled-modules=existing` 避免写用户预编译目录；普通环境可省略。
MATLAB 在本机需于沙箱外启动以加载设置/ApplicationService。未新增 Julia/MATLAB 依赖。
`include` 不自动计算。`--quick` 现在是快速入口验证，不生成低分辨率正式图片。
默认 `--validate` 不运行旧的高精度/SVD 验证流程。

正式输出：

- `data/ex5_volterra_schur_besselj1_pseudospectrum.csv`：320×300 主网格。
- `data/ex5_volterra_schur_besselj1_local.csv`：201×199、h/8 完整局部网格。
- `data/ex5_volterra_schur_besselj1_bands.csv`：h/32 稀疏带区的 17177 个已计算样本。
- `data/ex5_volterra_schur_besselj1_summary.txt`：来源、参数和有效/失效点统计。
- `figures/ex5_volterra_schur_besselj1.pdf`、`.png`：Julia，保留 720×480 画布。
- `figures/ex5_pseudospectrum.pdf`、`.png`：MATLAB，保留原共享物理尺寸、InnerPosition、字体、线宽和 0.6 cm 色条间距。

正式 CSV 使用原 CSV 的**前 18 列**，保留原始 rho、log10 值、QR/Lanczos 诊断、状态和 `plot_valid`。
数据按 x 外层、y 内层排序；带区只存实际采样坐标，不能按完整网格直接 reshape。
绘图只接纳 `plot_valid=1` 且有限的 `log10_pse`；未采样点、无效点和精确原点保持 NaN。
CSV 中不同来源仍可区分，未采样点不计作求解失败。不填孔、不平滑、不强制闭合。

## 固定算法与网格

默认仍为原 **VoltMat_Leg 矩阵构造 + 自适应 QR + 连续算子 Lanczos**。
核插值、矩阵、QR 和 Lanczos 全部使用 Float64/ComplexF64。
Duffy–Legendre 插值、CH/Adams 递推、带状组装、正交归一缩放及核心算法均未修改。
核容差/平台容差固定为 `5e-15`，初始插值阶数 24，核系数块 24×16，`dropzeros_tol=0`。
固定选项为 `PseOptions(20,10,1e-3,eps(Float64),100.0,true,1,0,true)`，不调用强化 retry64 配置。

主网格固定 **320×300**，计算及显示区域固定 **[-0.4,0.4]×[-0.5,0.2]**。
局部区域仍由原 `local_axes` 确定，冻结值为
`[-0.031347962382445145,0.031347962382445145] × [-0.04857859531772575,0.009364548494983277]`。
h 表示各方向主网格间距：

| 阶段 | 实际样本数 | 用途 |
|---|---:|---|
| 主网格 | 96000 | 10^-1 至 10^-6 |
| h/4 局部 101×100 | 10100 | 局部起点，后续复用 |
| h/8 局部 201×199 | 39999 | 10^-7 至 10^-11 |
| h/16 带区 | 7401 | 中间加密：跨低两层单元、相邻无效边界及保护带 |
| h/32 带区 | 17177 | 最终 10^-12、10^-13 |

原实验选区规则提取为共享函数 `refined_coordinates64`，没有重新设计。
共享顶点直接复用；新点调用原 `continuous_pse(...;options=PseOptions())`。
每条等值层完整取自一张网格，不在轮廓中拼接主网格与局部网格。

## 精度与原点限制

| epsilon | 冻结 h/32 虚轴下交点 | 对冻结高精度根的绝对位置误差 |
|---|---:|---:|
| 1e-12 | -0.019709719226608614 | 5.65e-8 |
| 1e-13 | -0.01770261393463005 | 2.41e-8 |

低层**已解析主体**位置误差较小；在 `Im(z)<=-0.00526755852843` 内，两层各有一条主体弧线。
原点附近仍有缺口和短线段，最终全域 `1e-12/1e-13` 分量数分别为 3/15。
这不代表尖端闭合已认证，继续加密也不保证误差单调下降。

现有判据要求 `100eps(Float64)/rho < 1`，即有效样本必须满足 `rho > 2.220446049250313e-14`。
**默认不绘制 1e-14，也不在色条中暗示该层已恢复。** 未修改判据或重新接纳被拒绝值。

前期实验报告、误差表、诊断数据、比较脚本及 8 张实验图片已收纳至
[快照归档](reference/source_snapshot.zip) 的 `float64_experiment/` 下，原内容未修改。
报告位于 `float64_experiment/data/float64_grid/REPORT.md`。
这些历史比较图保留十四层参考上下文，其中 1e-14 标明不可用，不属于默认正式输出。

## 原高精度版本：独立可选参考

原两个 CSV、summary、Julia/MATLAB 四个图片文件已**原样移动**到 `reference/data`、`reference/figures`，文件名和字节内容不变。
原 `ex5_precision.jl`、连续算法和 VoltMat_Leg 源码留在原处且未修改。
`reference/source_snapshot.zip` 保存切换前的入口、绘图脚本、README 和核心源码快照；
其中 `float64_default/` 还保存当前默认版本相对基准提交的源码覆盖文件，便于恢复精确代码。
原验证日志仍在 `data/validation`，原哈希清单仍为 `data/float64_grid/baseline_sha256.csv`。
如需重做前期比较，可将归档 `float64_experiment/` 下的内容恢复到本目录；默认运行不需要这些文件。

```powershell
# 仅根据参考 CSV 重绘，不运行高精度补算
julia --compiled-modules=existing --project=. examples/ex5_psespectra/ex5_volterra_schur_besselj1.jl --reference --plot-only
matlab -batch "setenv('VOLTOPT_EX5_MODE','reference'); run('examples/ex5_psespectra/ex5_plot.m')"

# 可选：原高精度完整计算/原验证流程，可能耗时较长
julia --compiled-modules=existing --project=. examples/ex5_psespectra/ex5_volterra_schur_besselj1.jl --reference
julia --compiled-modules=existing --project=. examples/ex5_psespectra/ex5_volterra_schur_besselj1.jl --reference --validate
```

参考模式新结果仅写入 **reference/recomputed/**，永不覆盖冻结文件。
参考绘图优先读取 `reference/recomputed/data` 的完整重算数据；不存在时读取原冻结参考。
参考模式保留原来的 10^-1 至 10^-14，与默认计算、选区和绘图隔离。

## 冻结与验证

版本锚点为基准提交 `8c5a8f1244d7ab5beb9cbd911c06327410baccde`，加上 [default_freeze.toml](data/float64_grid/default_freeze.toml) 中源码、README 及数据的 SHA256。
未提交用户的其他工作区修改；“基准提交 + 精确文件哈希 + 留存源码”标识本次交付。
默认复用及验证必需的 `main.csv`、`local4.csv`、`local8.csv`、`band16.csv`、`band32.csv` 保持原样；
正式三个 CSV 逐字节复用其中 `main.csv`、`local8.csv`、`band32.csv`。其余实验文件内容原样归档。
默认无参数仍从核开始计算，`--reuse-frozen` 是显式复用选项。

本轮没有重跑完整大网格或高精度补算，验证包括：

- 小网格执行同一完整流程，不读取 CSV；参数、类型和掩码检查。
- 全尺寸带区选点、父子复用、边界和正式数据一致性检查。
- Julia/MATLAB 实际绘图数组逐值比较，以及等值层、颜色条、画布、布局检查。
- 原高精度数据/图片及核心源码哈希检查，可选参考重绘检查。

详细记录见 [default_validation.log](data/float64_grid/default_validation.log)。
默认实现由 Julia 主入口、`ex5_plot.m`、共享原策略的 `ex5_float64_grid.jl` 和验证脚本组成。
新增 `ex5_validate_float64.jl`、冻结清单、验证日志及正式 `_bands.csv`；正式数据/图片已切换，旧高精度七个文件原样迁移，另增加一个压缩源码快照。
未改 `src`、`ex5_continuous_pseudospectrum.jl`、`ex5_precision.jl`、共享绘图工具、Project/Manifest、论文 TeX 或其他例子。

恢复旧模式可使用 `--reference`。若需撤销默认切换，可从源码快照恢复两个入口/README，再将 `reference/data`、`reference/figures` 的冻结文件放回原位；操作前另存当前正式 Float64 输出。

目录清理后，`data/float64_grid` 仅保留上述 5 个必要网格、原基线哈希、当前冻结清单和验证日志。
23 个历史实验文件已移入现有快照包，删除了空的 `figures/float64_grid` 目录，没有新增散落文件。
清理前的冻结清单、日志和 summary 位于归档 `cleanup_before/`；清理后的文档及入口覆盖文件位于 `cleanup_default/`。
