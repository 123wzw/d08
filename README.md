# WebGPU 流体模拟

基于 WebGPU 的实时流体模拟项目，使用稳定流体算法（Stable Fluids）实现。

## 功能特性

- **计算着色器**: 使用 WGSL 实现流体模拟核心步骤
  - 平流（Advection）: 半拉格朗日方法，双线性采样
  - 扩散（Diffusion）: 高斯-赛德尔迭代
  - 投影（Projection）: 压力求解与梯度减法
  - 外力施加（External Force）
  
- **Ping-Pong Buffer**: 使用双纹理缓存技术存储速度场、压力场和染料密度场

- **染料注入系统**:
  - 独立的染料纹理通道，随速度场平流
  - 鼠标拖拽时同时施加外力并注入染料
  - 硬件线性采样，平滑渲染

- **颜色选择器**: 可自定义注入染料的颜色

- **交互控制**:
  - 鼠标拖拽: 注入彩色染料并施加外力
  - 滚轮: 调整流体粘度（0 ~ 1）
  - 颜色选择器: 自定义染料颜色

## 项目结构

```
.
├── shader.wgsl      # WGSL 计算着色器和片段着色器
├── simulator.ts     # 流体模拟逻辑（计算管线）
├── renderer.ts      # 渲染逻辑（渲染管线）
├── index.html       # 主页面和交互控制
├── package.json     # 项目配置
├── tsconfig.json    # TypeScript 配置
└── README.md        # 说明文档
```

## 运行要求

- 支持 WebGPU 的浏览器（Chrome 113+, Edge 113+）
- Python 3（用于启动本地服务器）或其他 HTTP 服务器

## 运行方式

### 方法 1: 使用 Python 服务器

```bash
# 安装依赖（可选，用于 TypeScript 编译）
npm install

# 启动 HTTP 服务器
python -m http.server 8080
```

然后在浏览器中访问: `http://localhost:8080`

### 方法 2: 使用其他 HTTP 服务器

你也可以使用任何 HTTP 服务器来提供静态文件服务，例如:

- Node.js: `npx serve`
- VS Code: 使用 Live Server 扩展

## 使用说明

1. **鼠标拖拽**: 在画布上按住鼠标并拖动，可以在流体中施加外力
2. **滚轮调整**: 向上滚动增加粘度，向下滚动减少粘度
3. **观察效果**: 颜色变化表示流体的速度方向和大小

## 算法说明

本项目基于 Jos Stam 的 Stable Fluids 算法，主要步骤包括:

1. **添加外力**: 根据用户交互添加速度
2. **扩散**: 速度在粘性流体中扩散
3. **平流**: 速度场自对流
4. **散度计算**: 计算速度场的散度
5. **压力求解**: 使用泊松方程求解压力场
6. **梯度减法**: 从速度场中减去压力梯度，得到无散度场

## 技术栈

- WebGPU API
- WebGPU Shading Language (WGSL)
- TypeScript
- HTML5 Canvas

## 许可证

MIT License
