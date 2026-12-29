# 口算作业识别反馈闭环

本项目用 YOLO11n 检测口算区域，用 PP-OCRv5 识别框内文字。网页记录错误后，通过 Label Studio API 生成包含原图、检测框、预测文本和模型版本的复核任务。复核导出可构建新的训练数据快照。

![系统架构](results/architecture.png)

## 代码入口

- `service.py` 提供识别、反馈、模型切换和回滚接口。
- `inference.py`、`detector_worker.py` 和 `ocr_worker.py` 负责检测和识别。
- `label_studio.py` 和 `export_annotations.py` 负责反馈任务导入、预标注及导出转换。
- `prepare.py`、`train.py`、`train_reviewed.py`、`audit.py`、`replay.py` 用于数据版本、训练、审计与评估。

## 实验与演示

低置信度选样和随机选样各训练三轮，每轮各补 20 页，使用同一套 58 页锁定测试集做最终评价。第三轮的检测 mAP@0.5 分别为 0.9696 和 0.9750，OCR 整式准确率分别为 95.95% 和 94.92%。真实反馈复标后，复训版的测试结果低于线上版本，部署保留 `feedback_r3`。[九个模型的指标账本](results/round_ledger.csv)

现场运行和历史评估使用课程提交方提供的精简复现包。包内附测试数据快照、可运行权重和运行依赖指引。在已配置的 Windows Python 环境中进入复现包的 `arithmetic_loop`，依次执行：

```powershell
python rebase.py
python service.py
```

在运行该服务的电脑上访问 `http://127.0.0.1:7870` 可操作识别与反馈。现场启动本机 Label Studio，再用 `connect_label_studio.py` 配置本人访问令牌。上传图片、上报实际错误，并按网页显示的任务号在 Label Studio 查看预填标注。

历史评估可在复现包运行 `python replay.py human_81b544a39662`。依赖见 `requirements-core.txt`。课程报告、实际数据和模型权重由提交方提供给评阅人。

## AI 协作

AI 参与了主体代码和实验脚本的生成与调试、图表及报告初稿。组员完成了实际错误上报、标注复核、计时对照和材料核对。运行日志、标注导出和锁定测试集重放用于核验。
