# 基于单帧推理的多帧推理对分工具

## 使用步骤

1 在工具根目录执行MDC_multi_infer.py， 不同模型和输入需要调整这个脚本，具体调整细节在脚本里面有明确写出：

python script/multi_infer_tool/MDC_multi_infer.py

2 导出多帧推理output和原始output的对分结果：

python script/multi_infer_tool/result_compare.py --py "原始output文件夹路径" --om "推理output文件夹路径" --atol 0.2 > results.txt

3 所有帧的所有output的对比都在results.txt 运行脚本解析, 运行完成后会打印出每一个输出的精度差异的平均值

python script/multi_infer_tool/analyze_results.py --txt results.txt

以上3步  第一步是必须要在台架上做的， 第二和第三步也可以挪到本地做对比

