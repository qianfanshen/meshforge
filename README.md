# MeshForge

**A browser-native mesh geometry engine with an LLM agent toolchain — zero runtime dependencies.**

手写 WebGL2 渲染器 + 纯 TypeScript 几何内核(半边邻接 / CSR 稀疏 + 预条件共轭梯度 / 堆式 QEM / ARAP)+ 结构化 tool-use 驱动的 AI Agent 层。`package.json` 里没有任何 runtime dependency——渲染、数学库、稀疏求解器、Agent 循环全部从零实现。

> 本项目是对我本科《几何计算前沿》课程大作业(Python + Open3D)的完全重写:
> 同一组算法,从"课程作业级"实现(稠密 O(n²) 矩阵、无预分解、无优先队列、UI 线程阻塞、上限约 1 万顶点)
> 升级为浏览器里可交互的工程实现——并在重写过程中定位并修复了当年没发现的 **4 个数学正确性 bug**(见下)。

## 在线 Demo

- 打开页面即载入 Kitten(24,956 顶点 / 49,912 面),支持拖放本地 OBJ
- Agent 面板支持 **双后端 BYOK**:Anthropic Claude 直连,或任何 OpenAI-compatible 端点(Qwen/GLM 等,默认阿里云百炼)——Key 只存浏览器本地
- 没有 API Key 也能看:**「无 Key 回放演示」** 播放一条预录轨迹(其中所有工具调用与结果都是真实执行记录,解说为脚本编排,界面有明确标注)

## 功能与实测数据

以下均为 Chrome / Apple M3 Pro 实测(`performance.now()`,详见各算法源码内的计时):

| 模块 | 实现 | 实测 |
|---|---|---|
| 渲染 | 手写 WebGL2:Blinn-Phong / 线框叠加 / UV 棋盘格 / 选区点高亮,零 3D 库 | 49,912 面单帧 CPU 提交 < 0.1ms(GPU 远未到瓶颈) |
| GPU 拾取 | ID-buffer 离屏 pass,面片 ID 编码进 RGB,readPixels O(1) 读回 | 单击拾取毫秒级 |
| Laplacian 平滑 | cot 权重;显式=归一化流(Jacobi 式);隐式=后向 Euler 弱形式 (M−λ_eff L)x=Mx,λ 按平均顶点面积无量纲化(替代原版 ×200000 魔法数) | 49,912 面:显式 10 步 38ms;隐式 1 步 300ms(PCG 132 iters) |
| QEM 简化 | Garland–Heckbert,二叉堆 + 惰性失效(版本号),边界约束 quadric,link condition + 法向翻转守卫 | 49,912 → 5,000 面 **387ms**(原课程 Python 版在此规模因 O(V·P) 全表重排不可交互) |
| Tutte 参数化 | **按环序**遍历边界(修复原版最严重 bug)+ 弧长摆圆,uniform / clamped-cotan 权重,翻转计数 + 面积失真指标 | 9,120 面半球 91ms,**0 翻转**;cotan 面积失真 0.171 vs uniform 0.366 |
| ARAP 变形 | Sorkine & Alexa 2007 局部-全局迭代:消元法约束保 SPD、PCG 热启动、手写 3×3 极分解(Jacobi 特征分解 + 反射修正) | 拖拽 4,609 顶点 **13ms/帧(≈77fps)**;24,956 顶点 ~62ms/帧;松手后 tol 1e-6 精确收敛 |
| 稀疏求解器 | 手写 CSR + Jacobi 预条件 CG(浏览器无可用的稀疏直接法 npm 包) | 上述所有隐式解全部经它求解 |

## Agent 层设计

**架构立场:LLM 通过 strict-schema tool-use 调用确定性几何算法——不是 codegen。** 同样输入永远同样输出,行为可复现、可评测。

- **8 个强类型工具**:`get_mesh_stats` / `select_vertices` / `laplacian_smooth` / `simplify` / `tutte_parameterize` / `arap_deform` / `render_screenshot` / `undo`,全部 `additionalProperties: false`
- **命名选区是一等公民**:工具间传选区名而非裸顶点数组,避免 token 爆炸,并让「选区 → ARAP」的跨工具组合成立
- **数值 + 视觉双反馈**:每个 tool_result 回传量化指标(Dirichlet 能量、体积变化、UV 翻转数、ARAP 能量),system prompt 要求 agent 先读数值、必要时才截图——预录演示里就有一次真实的自适应重试:λ=1 平滑导致体积 −5.7% 超限 → agent 撤销 → λ=0.4 重试 → −2.5% 达标
- **手写 tool-use 循环**(无 LangChain):`while (stop_reason === 'tool_use')`,所有 tool_result 合并进同一条 user 消息,失败返回 `is_error`,20 轮硬上限;OpenAI-compatible 路径把截图以 `image_url` 用户消息补发(该协议 tool 消息只支持文本)
- **轨迹录制/回放**:每次会话自动录制;内置一条预录轨迹供无 Key 演示

## 修复的 4 个历史 bug(课程原版)

1. **ARAP SVD 反射修正是 no-op**:原版 `U[:0] *= -1` 是空切片;正确做法是 det(R)<0 时翻转最小奇异值对应的 U 列(本版 `arap.ts` 的 `polarRotation`,并有单测覆盖 det(R)=+1)
2. **拖拽平移分量被丢弃**:原版变形矩阵按列向量约定构造、却按行向量施加并删去 w 分量;本版直接以 handle 目标位置为约束,从设计上消除该类错误
3. **Tutte 边界未按环序摆放**:原版边界顶点取自无序 set 直接等距摆圆,一般网格上参数化大面积翻转;本版沿边界半边遍历成环 + 弧长参数化,半球实测 0 翻转
4. **QEM 奇异回退分支必崩**:原版引用尚未创建的属性,奇异 Q 一触发即 AttributeError;本版奇异时在 v1/v2/中点三者中取代价最小者

> 诚实说明:课程原版的 ARAP 模块文件头注明参考了 leventt/arap;本仓库的 ARAP 按 Sorkine & Alexa 2007 原论文重新实现。其余三个模块为课程原创实现的重写。

## 架构

```
┌─ Agent 层 ────── 手写 tool-use 循环 · 8 个 strict 工具 · 双反馈 · 轨迹回放 · Claude/OpenAI-compatible 双后端
├─ 交互层 ──────── ID-buffer GPU 拾取 · 笔刷选区(handle/锚点) · 相机平行平面约束拖拽
├─ 渲染层 ──────── 手写 WebGL2(mat4/相机/着色器全部自写,零 3D 库)
└─ 几何内核 ────── 纯 TS:CSR 邻接(TypedArray,零对象开销) · 环序边界遍历 · cot 权重
                   CSR 稀疏矩阵 + Jacobi-PCG · 堆式 QEM · 3×3 极分解
```

## 本地运行

```bash
npm install        # 只有 vite + typescript 两个 devDependencies
npm run dev        # http://localhost:5199
npm test           # 四个算法模块的单元测试(node --experimental-strip-types,无测试框架依赖)
npm run build      # 常规构建
npm run build:single  # 单文件构建(整站内联为一个 HTML,便于离线演示)
```

## Roadmap

- [ ] 重算法迁入 Web Worker(transferable),消除大网格操作时的 UI 卡顿
- [ ] ARAP 大网格提速:预分解 sparse Cholesky(纯 TS 或 Eigen→WASM 对照组),目标 10 万顶点 60fps 拖拽
- [ ] WebGPU compute 显式平滑(CSR gather 式,storage buffer 直连 vertex buffer 零拷贝)
- [ ] benchmark 页:vs meshoptimizer-wasm 公开基线
- [ ] SlimSAM 语义选区(transformers.js):点一下"耳朵" → 2D mask → face-ID buffer 反投影 → 命名选区 → ARAP

## License

MIT
