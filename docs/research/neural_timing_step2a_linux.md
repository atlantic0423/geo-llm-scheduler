# Step 2A-Patch 离线预检与单卡训练

部署目录使用经身份和挂载核验的独立持久卷。上传归档及外部校验和后，执行 sha256sum -c 和解压。包内 public 仅含公开契约与 Dev。data 中的索引和全部 3,300 个输入及 19,800 个骨架沿用冻结版本。

运行 bash scripts/prepare_neural_linux.sh，使用 /workspace/envs/wangchong_train/bin/python 及包内 vendor/pybind11。脚本执行 SHA 检查、C++17 离线编译、原生 exact 差分、断点测试与单卡吞吐测量。preflight_linux_3090.json 保存实测吞吐、训练日程和估时。

确认 GPU 0 空闲后执行 bash scripts/launch_server_train.sh。脚本选用预检课程和单 GPU、全局批量 8、微批量 4、C++ 线程 8。每个课程轮次遍历 当前规模所有实例的六种骨架，并插入较小规模回放。中断后使用 bash scripts/launch_server_train.sh --resume，训练追加已核验的断点后续步。每 100 个更新和每轮结束写原子 checkpoint。

运行目录 run 下有训练状态、stdout、stderr、train_progress.jsonl、launch_meta.json 和 train.pid。正式训练后脚本自动对 best_200.pt 运行公开 Dev MVP，摘要保存为 run/mvp_eval_summary.json。公开配对数据可单独提供给 MVP 的 --paired 和 --paired-audit 参数。
