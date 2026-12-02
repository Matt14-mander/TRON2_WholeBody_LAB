# 单机 SFYG 末端拉力对照

在服务器仓库根目录激活 `limx` 环境。运行入口默认从同目录读取 S1 的 MuJoCo 校正参数，并用 checkpoint 哈希核对 teacher、student 和底层策略的配对关系。机械臂保持搬运姿态，力沿机身 +X 方向施加在末端负载质心。

```bash
R="$PWD/logs/rsl_rl"
ARGS=(--controller both
  --low "$R/sfyg_robust_5000_gpu1_20261027_131013/exported/model_5000"
  --student "$R/sfyg_student_s1_gpu0_500_20261107_141132/train/model_500.pt"
  --teacher "$R/sfyg_teacher_t1_20261028_130353/train/model_5000.pt")
python -u scripts/mujoco/run_sfyg_endpoint_pull.py "${ARGS[@]}" --duration 40
```

在有图形桌面的终端运行。前三秒静置，随后左键按住青色负载向屏幕右侧拖动，每 20 像素增加 1 N，上限 8 N，松手撤力。最后三秒自动撤力。保持窗口打开直到 teacher 重放结束。

纯 SSH 可以用同一组参数运行 `--headless --sweep`。要复核任意一次鼠标拉力，使用 `--headless --replay /path/to/force.json`。输出目录会打印在终端，包含拉力曲线、两个控制器的逐帧日志及 `summary.json`。

`native_fx` 是原始 S1 估计。校正分支先加六个关节的位置零偏，再将估计 Fx 减去标定零点、乘以 1.5444，得到 `preclip_fx`；其 8 N 上限处理结果记为 `actor_fx`。teacher 直接使用仿真真值，teacher 日志中的估计值来自在同一轨迹上运行的 S1 估计器。`forward_idle_agreement` 对比参考速度 Fx/40 与控制器指令是否超过 0.02 m/s。用 `vx_rmse` 另行衡量实际跟随速度。
