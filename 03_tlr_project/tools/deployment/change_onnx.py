import onnx
from onnx import numpy_helper
import onnxruntime as rt

def modify_element_type(onnx_path, output_path):
    # Load the ONNX model
    model = onnx.load(onnx_path)

    # Iterate through the nodes and modify the type
    for node in model.graph.node:
        if node.op_type == 'GatherElements':
            node.op_type = 'MDCGatherElements'

    # Save the modified model to a new ONNX file
    onnx.save(model, output_path)

if __name__ == "__main__":
    onnx_path = "/nas_fsd/wsy_data/code/Tlr_Sequence/model_inference_result/onnx_file/simplifye2e_tlr_base.onnx"
    output_path = "/nas_fsd/wsy_data/code/Tlr_Sequence/model_inference_result/onnx_file/simplifye2e_tlr_base_modified.onnx"
    modify_element_type(onnx_path, output_path)
