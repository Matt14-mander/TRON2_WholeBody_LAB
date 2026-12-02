# 单机 SFYG 末端拉力对照

在服务器仓库根目录激活 `limx` 环境。运行入口默认从同目录读取 S1 的 MuJoCo 校正参数，并用 checkpoint 哈希核对 teacher、student 和底层策略的配对关系。机械臂保持搬运姿态，力在机身 XYZ 坐标系中指定，每个物理步旋转至世界坐标系，施加在末端负载质心。

```bash
R="$PWD/logs/rsl_rl"
ARGS=(--controller both
  --low "$R/sfyg_robust_5000_gpu1_20261027_131013/exported/model_5000"
  --student "$R/sfyg_student_s1_gpu0_500_20261107_141132/train/model_500.pt"
  --teacher "$R/sfyg_teacher_t1_20261028_130353/train/model_5000.pt")
python -u scripts/mujoco/run_sfyg_endpoint_pull.py "${ARGS[@]}" --duration 40
```

在有图形桌面的终端运行。前三秒静置，随后左键按住青色负载。向右/左拖为 +X/−X，向上/下拖为 +Y/−Y，滚轮叠加 +Z/−Z。按住 Shift 再点选，可上下拖动单独调 Z。平面每 20 像素为 1 N，滚轮每格为 1 N，合力模长上限 8 N，松手撤力。最后三秒自动撤力。保持窗口打开直到 teacher 重放结束。

橙色箭头表示真实合力，浅蓝表示 student 估计的水平分量，机身上的绿色箭头表示实际线速度。机身短轴红/绿/蓝对应 X/Y/Z。T1 的特权输入与 S1 的估计量是 Fx、Fy、Mz；Fz 只作用于物理模型。T1/S1 的原始执行接口只发布前向速度，反向、侧向与垂向为训练分布外诊断。力标定仅覆盖正 Fx。

使用 `--axis-sweep --duration 60` 自动依次施加 ±X、±Y、±Z 各 8 N，方向之间有撤力时间。汇总中的 `directions` 按方向给出均值。使用 `--controller planar_probe` 单测底层，直接用水平真力除以 40 给 vx、vy，偏航指令为零，Z 保留真实动力学；可以重放同一 force.json 对照。
纯 SSH 可以用同一组参数运行 `--headless --sweep`。要复核任意一次鼠标拉力，使用 `--headless --replay /path/to/force.json`。输出目录会打印在终端，包含拉力曲线、两个控制器的逐帧日志及 `summary.json`。

`native_fx` 是原始 S1 估计。校正分支先加六个关节的位置零偏，再将估计 Fx 减去标定零点、乘以 1.5444，得到 `preclip_fx`；其 8 N 上限处理结果记为 `actor_fx`。teacher 直接使用仿真真值，teacher 日志中的估计值来自在同一轨迹上运行的 S1 估计器。`forward_idle_agreement` 对比参考速度 Fx/40 与控制器指令是否超过 0.02 m/s。用 `vx_rmse` 另行衡量实际跟随速度。

## 核对力档与速度死区

在同一环境中，把一次 endpoint pull 生成的 student.jsonl 或 teacher.jsonl 传给诊断脚本。它会按受力方向与每 2 N 分箱，统计实际执行的 vx 指令均值、分位数、归零占比、实测 vx 和双脚离地次数。再绕过高层，将整段指令分别在原拉力和零拉力下从头重放。对照报告中的 max_replay_vx_error 核对本机与源日志的复现误差。

```bash
python -u scripts/mujoco/diagnose_sfyg_endpoint_speed.py \
  --steps "$OUT/student.jsonl" \
  --low "$R/sfyg_robust_5000_gpu1_20261027_131013/exported/model_5000" \
  --output "${OUT}_speed_student"
```

附加的直接给速测试每档独立重置，静置 3 秒，恒定前向指令与前向力同时保持 8 秒，再同时撤掉 3 秒。默认扫描 0、4、6、8 N，速度可用 --speeds 指定，力可用 --loads 指定。结果写入输出目录中的 summary.json。
