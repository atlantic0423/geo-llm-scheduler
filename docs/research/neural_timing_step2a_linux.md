# Step 2A Linux 准备与后续入口

部署包使用独立的 3,000 训练 / 300 验证输入及每例六个 MS。public 下保存 30 个 Dev 及 960 个冻结骨架的规则曲线对照。训练输入从 data/train_index.json 按 split 读取，模型静态张量仅包含物理数值。

服务器获得明确授权后，在目标 Linux 目录解压包。对照外部 SHA256 检查归档。运行 bash scripts/prepare_neural_linux.sh，逐文件检查 SHA256、创建 Python 3.12 环境、安装 CUDA 12.4 对应的 PyTorch、构建同一 native.cpp 并运行短冒烟。需要 g++ C++20、Python 3.12 venv、PyTorch wheel 下载网络和 NVIDIA CUDA 12.4 兼容驱动。运行服务器已有 venv 时也可以使用 PYTHON=/path/to/python3.12 bash scripts/build_neural_timing.sh，确保 NumPy、pybind11 与 PyTorch 在同一环境。整个预检只执行冒烟。

正式训练由未来的独立授权触发。把源码、原生库加入 PYTHONPATH，指定单卡设备。RTX 3060 Ti 8 GiB 默认微批 1，RTX 3090 Ti 24 GiB 默认微批 4，有效批大小 4。OOM 会重做同一个更新并减半微批。使用后续命令时填写自己的持久目录：

    export PYTHONPATH="$PWD/src:$PWD/build/neural_timing"
    .venv-neural/bin/python -B scripts/train_neural_timing.py --data data --out /persistent/neural_timing_run --device cuda:0 --confirm-formal-training

续跑增加 --resume。训练采用 50→100→200 的十轮课程、较小规模回放、每偏好 G=8 条轨迹、冻结 exact 对齐的物理账单、留一基线、熵正则和原子 checkpoint。正式输出目录不得指向包内的 data 或 public。

获得训练权重后，固定检查点再执行 Dev MVP：

    .venv-neural/bin/python -B scripts/eval_neural_timing_mvp.py --checkpoint /persistent/neural_timing_run/best_200.pt --dev public/dev_30 --skeletons public/dev30_eval_skeletons.json --out /persistent/neural_timing_mvp

MVP 给出同骨架规则对照、相对 EST 的共同 Flow 限制账单、并发秒数、整批墙钟和相对于有限独立枚举的 Kendall 系数。有限参考只覆盖已评估的候选。

检查点冻结后，可以同时传入公开的 --paired paired_36 和 --paired-audit paired_diff_audit.json。评测记录 P02 的并峰窗功率和 P03 对同一对输出时序的跨侧复价方向。配对数据随公开基准单独管理。
