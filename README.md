# virtual_structure_lab

`virtual_structure_lab` 是一个独立的 Python 点云算法实验平台，用来验证“虚拟局部几何结构场”是否具有两个核心性质：

1. 同一局部结构在相邻 LiDAR 帧中计算出的结构方向/结构张量是否稳定；
2. 不同局部结构计算出的结构方向/结构张量是否具有区分性。

当前版本新增了基于 **ring image 四邻域** 的虚拟结构方向算法：对每个点 `p_i`，取上、右、下、左四个邻居，构造四个相对向量，顺时针叉乘并尺度化，合成为虚拟结构方向 `g_i`，再构造结构张量 `G_i = g_i g_i^T`。该算法不是 PCA 法向量估计，也不要求 `g_i` 是真实物理曲面的法向量；它是由扫描拓扑诱导出的局部结构编码。

最重要的是，本版本加入了防止矢量合成抵消的置信度：

```text
s_i = ||sum_k b_k|| / (sum_k ||b_k|| + eps)
```

如果四个 `b_k` 方向相互抵消，`s_i` 会降低，该点会被降权或剔除。

## 安装

建议使用 Python 3.10 或更新版本：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

读取 ROS2 rosbag 的脚本必须在已安装并 source 的 ROS2 Python 环境中运行，所需 ROS 包包括 `rclpy`、`rosbag2_py`、`sensor_msgs_py` 和 `rosidl_runtime_py`。算法与合成测试不依赖 ROS2。

## 新增核心算法

### 1. Ring image 四邻域结构方向

主实现文件：

```text
src/vsf_lab/range_structure.py
```

主要函数：

```python
compute_ring4_structure_field(...)
```

对点 `p_i`，按 up/right/down/left 取四个邻居，计算：

```text
v1 = p_up    - p_i
v2 = p_right - p_i
v3 = p_down  - p_i
v4 = p_left  - p_i
v5 = v1

b_k = (v_k × v_{k+1}) / (||v_k|| ||v_{k+1}|| + eps)^2

a_i = sum_k b_k
g_i = a_i / ||a_i||
G_i = g_i g_i^T
s_i = ||sum_k b_k|| / (sum_k ||b_k|| + eps)
```

`G_i` 是 rank-1 归一化结构张量，`s_i` 是结构方向置信度。

### 2. 结构感知 voxel 降采样

主实现文件：

```text
src/vsf_lab/structure_downsample.py
```

主要函数：

```python
voxel_downsample_structure_field(field, voxel_size)
```

注意：ring4 模式下必须先在原始 filtered point cloud 上计算结构，再做结构感知 voxel downsample，不能先 voxel downsample 再计算结构，否则 ring image 的上下左右邻接关系会被破坏。

### 3. 连续结构张量场

主实现文件：

```text
src/vsf_lab/continuous_structure_field.py
```

主要类：

```python
ContinuousStructureTensorField
```

它把子地图中的离散结构点 `(q_j, G_j, s_j)` 插值为连续场：

```text
G_M(x) = weighted interpolation of nearby G_j
```

### 4. 纯结构场配准残差

主实现文件：

```text
src/vsf_lab/structure_field_registration.py
```

残差为：

```text
r_i = vec_sym(R G_i R^T - G_M(R p_i + t))
```

该残差不包含 ICP、point-to-plane、corner/surface、NDT 等传统几何残差，用于验证虚拟结构场本身是否具备位姿约束能力。

## 两帧重复性与区分性实验

推荐使用新 ring4 算法：

```bash
python scripts/run_two_frame.py \
  --bag /home/mt/dataset/YOUR_BAG \
  --topic /Bob/velodyne_points \
  --idx0 0 --idx1 1 \
  --structure_method ring4 \
  --n_scan 16 --horizon_scan 1800 \
  --voxel 0.15 \
  --ring4_min_confidence 0.05 \
  --align matrix --matrix T_10.txt \
  --match_radius 0.5 \
  --compute_discriminability
```

如果没有真值或外部位姿，也可以先用 ICP 仅作评价对齐：

```bash
python scripts/run_two_frame.py \
  --bag BAG_PATH --topic TOPIC \
  --structure_method ring4 \
  --n_scan 16 --horizon_scan 1800 \
  --align icp \
  --compute_discriminability
```

输出包括：

```text
mean_score / median_score                 # 向量相似度
mean_tensor_distance / median_tensor_distance
mean_tensor_score / median_tensor_score   # 结构张量相似度
discriminability_*                        # 正负样本区分性指标
```

## 纯结构场位姿优化实验

使用 `scripts/run_structure_field_registration.py` 验证连续结构张量场残差是否能估计两帧相对位姿：

```bash
python scripts/run_structure_field_registration.py \
  --bag /home/mt/dataset/YOUR_BAG \
  --topic /Bob/velodyne_points \
  --idx0 0 --idx1 1 \
  --n_scan 16 --horizon_scan 1800 \
  --voxel 0.15 \
  --ring4_min_confidence 0.05 \
  --field_radius 0.8 \
  --field_sigma 0.35 \
  --lambda_support 0.05 \
  --max_residual_points 5000 \
  --max_nfev 50
```

如果有参考位姿，仅用于评价，不进入优化残差：

```bash
python scripts/run_structure_field_registration.py \
  --bag BAG_PATH --topic TOPIC \
  --eval_matrix T_10_gt.txt
```

也可以加入 ICP 结果作为评价参考，但 ICP 不进入结构场优化目标：

```bash
python scripts/run_structure_field_registration.py \
  --bag BAG_PATH --topic TOPIC \
  --icp_eval
```

## 指标解释

- `matched_ratio`：frame0 有效结构点中，变换后能在给定半径内找到有效 frame1 点的比例。
- `score = |g1·(R_10 g0)|`：无符号方向相似度，越接近 1 越好。
- `tensor_distance = ||R G0 R^T - G1||_F`：结构张量距离，越小越好。
- `tensor_score = 1 - tensor_distance / sqrt(2)`：张量相似度，越接近 1 越好。
- `confidence = ||sum_k b_k||/(sum_k ||b_k||+eps)`：防抵消置信度，越大说明四个局部叉乘方向越一致。
- `discriminability_pairwise_probability`：估计 `P(d_G^+ < d_G^-)`，越接近 1 说明正样本和负样本越可区分。

## 测试

```bash
pytest
```

当前包含 ring4 平面结构、置信度防抵消、结构张量归一化、张量重复性和连续结构场查询等测试。

## 解析雅可比与 Hessian 退化分析

连续子地图场现在同时提供 `G_M(x)` 与空间梯度：

```python
ok, Gm, sm, Jm, info = field.query_with_gradient(x)
```

位姿采用左扰动 `T = Exp(xi^) @ T_init`。每个有效 source 张量产生六维残差：

```text
r_i = sqrt(s_i s_M) vec_sym(R G_i R^T - G_M(R p_i + t))
```

优化器使用解析雅可比，不使用 scipy 数值差分。无效查询对应零行，不加入 Hessian 约束；固定 support penalty 也不会进入 Hessian。最终对真实结构残差的 `H=J^T J` 输出完整、平移块和旋转块特征值。

```bash
python scripts/run_structure_field_registration.py \
  --bag /home/mt/dataset/20260329 \
  --topic /cx/cloud --imu_topic /imu_data \
  --idx0 0 --idx1 10 \
  --n_scan 0 --horizon_scan 1800 \
  --initial_mode imu --imu_use_translation \
  --imu_gravity_mode auto_mean --imu_zero_z_translation \
  --field_radius 0.8 --field_sigma 0.35 \
  --max_residual_points 8000 --max_nfev 50 \
  --results_dir results_cx_structure_registration
```

IMU 在这里仅生成 `T_init`，不会产生优化残差。终端和 `structure_registration_metrics.json` 会输出 Hessian 特征值、数值秩、条件数和退化标志。

## Scan-to-submap

`run_scan_to_submap_structure_field.py` 维护滑动结构 keyframe submap。每帧依次执行 ring4、结构感知降采样、初值预测、纯结构张量场优化、Hessian 分析和可选 keyframe 插入：

```bash
python scripts/run_scan_to_submap_structure_field.py \
  --bag /home/mt/dataset/20260329 \
  --topic /cx/cloud --imu_topic /imu_data \
  --start_idx 0 --end_idx 200 --stride 1 \
  --n_scan 0 --horizon_scan 1800 --voxel 0.15 \
  --initial_mode imu --imu_use_translation \
  --imu_gravity_mode auto_mean --imu_zero_z_translation \
  --submap_keyframes 10 --keyframe_stride 1 \
  --field_radius 0.8 --field_sigma 0.35 \
  --max_residual_points 8000 --max_nfev 30 \
  --results_dir results_scan_to_submap
```

输出：

```text
trajectory_tum.txt
trajectory_matrix.txt
frame_metrics.jsonl
submap_debug.npz
```

`frame_metrics.jsonl` 中每帧都记录有效残差点、无效查询比例、优化前后代价以及 Hessian 全量/平移/旋转特征值。平移块接近零表示结构场空间梯度不足；旋转块接近零表示张量方向分布单一。

## 针对你的 `20260329` ROS2 bag 的推荐运行方式

该 bag 的信息为：

```text
Bag path: /home/mt/dataset/20260329
LiDAR topic: /cx/cloud
LiDAR frame_id: laser_link
IMU topic: /imu_data
IMU frame_id: imu_link
Point fields: x, y, z, intensity, ring, time
PointCloud2 point_step: 32
Cloud rate: about 10 Hz
IMU rate: about 100 Hz
```

本程序是**离线 Python 实验程序**，不是 ROS2 节点；它通过 `rosbag2_py.SequentialReader` 直接读取 bag 目录或 db3 文件，不订阅实时 topic。

### 运行环境

建议在 Ubuntu 22.04 + ROS2 Humble 中运行：

```bash
cd ~/Downloads/virtual_structure_lab
source /opt/ros/humble/setup.bash
python3 -m venv .venv --system-site-packages
source .venv/bin/activate
pip install -U pip
pip install -e .[test]
pytest -q
```

必须使用 `--system-site-packages`，否则虚拟环境可能找不到 ROS2 自带的 `rosbag2_py`、`rclpy`、`sensor_msgs_py`。

### 检查 ring4 重复性和区分性

```bash
python scripts/run_two_frame.py \
  --bag /home/mt/dataset/20260329 \
  --topic /cx/cloud \
  --imu_topic /imu_data \
  --idx0 0 --idx1 1 \
  --structure_method ring4 \
  --n_scan 0 \
  --horizon_scan 1800 \
  --voxel 0.15 \
  --ring4_min_confidence 0.05 \
  --align imu \
  --imu_rotation_source auto \
  --match_radius 0.5 \
  --compute_discriminability \
  --results_dir results_cx_repeatability
```

这里 `--n_scan 0` 表示从点云 `ring` 字段自动推断，例如 ring 为 0..15 时自动得到 16。

### 纯结构场位姿估计：IMU 只作为初始值

```bash
python scripts/run_structure_field_registration.py \
  --bag /home/mt/dataset/20260329 \
  --topic /cx/cloud \
  --imu_topic /imu_data \
  --idx0 0 --idx1 1 \
  --n_scan 0 \
  --horizon_scan 1800 \
  --voxel 0.15 \
  --ring4_min_confidence 0.05 \
  --initial_mode imu \
  --imu_rotation_source auto \
  --field_radius 0.8 \
  --field_sigma 0.35 \
  --lambda_support 0.05 \
  --max_residual_points 5000 \
  --max_nfev 50 \
  --results_dir results_cx_structure_registration
```

重要说明：`--initial_mode imu` 只用 `/imu_data` 估计两帧之间的初始相对旋转，作为优化初值。优化目标函数仍然只包含虚拟结构张量场残差：

```text
r_i = vec_sym(R G_i R^T - G_M(R p_i + t))
```

不包含 ICP、point-to-plane、corner/surface 或 NDT 残差。因此这仍然是纯结构场位姿估计实验。

默认情况下，IMU 只提供旋转初值，平移初值为零。对于相邻 10 Hz LiDAR 帧，如果车辆运动较小，通常可以先这样验证。如果两帧之间平移较大，可临时扩大：

```bash
--field_radius 1.2 --field_sigma 0.5
```

也可使用已有里程计或人工粗值作为初始矩阵：

```bash
python scripts/run_structure_field_registration.py \
  --bag /home/mt/dataset/20260329 \
  --topic /cx/cloud \
  --idx0 0 --idx1 1 \
  --initial_mode matrix \
  --initial_matrix T_10_init.txt
```

### 关于 IMU-LiDAR 外参

当前默认 `--imu_lidar_extrinsic identity`，也就是假设 `imu_link` 与 `laser_link` 旋转外参为单位阵。这只适合初步调试。如果你有真实外参，请提供 4x4 的 `T_lidar_imu`：

```bash
--imu_lidar_extrinsic matrix --imu_lidar_matrix T_lidar_imu.txt
```

其中 `T_lidar_imu` 表示把 IMU 坐标系下向量变换到 LiDAR 坐标系下的外参。

## CX bag: ring4 + IMU preintegration initialization

This package is a Python offline experiment tool, not a ROS2 node. It reads ROS2 bags directly with `rosbag2_py`.

For the provided `20260329` bag, the default example scripts use:

- LiDAR topic: `/cx/cloud`
- IMU topic: `/imu_data`
- LiDAR frame: `laser_link`
- IMU frame: `imu_link`
- Point fields: `x, y, z, intensity, ring, time`

The repeatability and pure structure-field registration examples now enable IMU translation initialization by default:

```bash
bash scripts/run_cx_repeatability_example.sh /home/mt/dataset/20260329
bash scripts/run_cx_structure_registration_example.sh /home/mt/dataset/20260329
```

To test wider frame gaps:

```bash
IDX0=0 IDX1=10 bash scripts/run_cx_repeatability_example.sh /home/mt/dataset/20260329
IDX0=0 IDX1=20 bash scripts/run_cx_repeatability_example.sh /home/mt/dataset/20260329

IMU_INITIAL_VELOCITY=0.5,0,0 IDX0=0 IDX1=10 bash scripts/run_cx_structure_registration_example.sh /home/mt/dataset/20260329```

The IMU relative pose is used only to align frames or initialize optimization; it is not used as an optimization residual. The structure-field optimizer still uses only the tensor residual:

```text
vec_sym(R G_i R^T - G_M(R p_i + t))
```

Important: acceleration-only translation requires a correct initial velocity, bias, gravity, and extrinsic calibration. For large gaps or constant-velocity motion, IMU acceleration alone cannot infer translation if the initial velocity is unknown. The option `--imu_initial_velocity vx,vy,vz` is provided for experiments where an external velocity estimate is available. The propagated covariance is saved in the JSON metrics as `imu_pose_covariance`.
