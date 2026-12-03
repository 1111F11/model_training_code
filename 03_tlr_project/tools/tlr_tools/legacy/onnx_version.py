import onnx

# 打印当前安装的 ONNX 的版本
print("ONNX version:", onnx.__version__)

# 获取 ONNX 支持的 opset 版本列表
supported_opset_versions = onnx.defs.onnx_opset_version()
print("Supported opset versions:", supported_opset_versions)
