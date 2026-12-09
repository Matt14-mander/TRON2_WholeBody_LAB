# 双机器人 MuJoCo 搬运对照

在仓库根目录运行。前机面向后机倒走牵引，后机由主动臂 Teacher 控制。两机使用冻结的 robust_5000。准备好 robot_description 子模块、MuJoCo 3.2.7、PyTorch、NumPy、Matplotlib 和以下本机文件（不随 demo 提交）。

- `logs/hardware_bundles/sfyg_robust5000/{deployment.json,policy.pt}`
- `logs/rsl_rl/sfyg_omni_scratch_2048_7aZg8ht6/train/model_8000.pt`，也可用 `--teacher` 指定可信的兼容 checkpoint。

## 运行三组对照

以下命令在 PowerShell 中执行。去掉 `--gui` 可无窗口运行。每组独立创建 `logs/mujoco/pair_*`，完成全部回合后输出 summary.csv 和 paths.png。

```powershell
$env:MKL_THREADING_LAYER = "SEQUENTIAL"
$demo = "scripts/mujoco/probe_sfyg_pair.py"
$common = @("--substeps","4","--cruise","20","--cases","idle","straight","left","right")
python $demo @common --gui
python $demo @common --gui --spring
python $demo @common --gui --spring --tau 0.1
```

A 组使用末端球铰。B 组关闭两端球铰，按世界坐标系下物体把手与机械臂末端的位置差、速度差，在两端施加等大反向力。默认水平和垂直刚度为 200、800 N/m，阻尼为 20、40 N·s/m。C 组额外对 Teacher 输入使用时间常数为 0.1 s 的一阶低通滤波。三组均保留后机六关节动作，记录的力为后机抓取点未滤波的三维反力。

将三个实际输出目录按 A、B、C 顺序传给比较脚本。comparison.csv 和 comparison.png 写入 C 组目录。

```powershell
python scripts/mujoco/compare_sfyg_grips.py <A目录> <B目录> <C目录>
```

每回合 38 秒，前 3 秒静置，7–11 秒为转向窗口，34 秒时前机指令归零。比较脚本按这个时序统计，使用相同工况和时长的完整输出。路径误差从后机到达前机起始 X 坐标后计算，取到前机已走轨迹的最近距离，未到达时为 NaN。抓取偏差为两端中较大的连接点间距。停车速度 RMS 统计最后一秒。力及抓取偏差汇总排除前 3 秒，逐物理步数据保留在 *_force.csv。

## 其他诊断

```powershell
python $demo --gui --substeps 2 --cruise 20 --hold-arm
python $demo --gui --substeps 1 --cruise 20 --base-grips
```

第一条保持末端球铰并固定臂目标，第二条改用机身上的虚拟抓取点并固定臂目标。这两项只用于排查耦合问题。以上均为独立仿真测试，不会修改权重或导航训练配置。
