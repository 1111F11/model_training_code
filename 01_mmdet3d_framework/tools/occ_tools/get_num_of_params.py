import onnx_tool

root_path = "/media/hozon/lidar8t0/projects/perception-detection/production/x86/data/perception/detection/models/bevfusion/onnx"
model_path = root_path + "/obj.head.onnx"
onnx_tool.model_profile(model_path)