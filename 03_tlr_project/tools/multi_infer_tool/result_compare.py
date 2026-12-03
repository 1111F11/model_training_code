import os
import numpy as np
import argparse

def runs(om_folder, py_folder, atol_value):
    assert(os.path.isdir(om_folder)), "{} must be a folder".format(om_folder)
    assert(os.path.isdir(py_folder)), "{} must be a folder".format(py_folder)

    om_bins = get_bin_files(om_folder)
    py_bins = get_bin_files(py_folder)
    data_compare(om_bins, py_bins, atol_value)
    

def data_compare(om_bins, py_bins, atol_value):
    for(om_file, py_file) in zip(om_bins, py_bins):
        print("===>> compare {} and {}".format(om_file, py_file))
        om_data = np.fromfile(om_file, dtype=np.float32)
        py_data = np.fromfile(py_file, dtype=np.float32)
        try:
            result = np.testing.assert_allclose(om_data, py_data, atol=atol_value, rtol=1e-5, equal_nan=False)
            print("OK, It is equal.")
        except AssertionError as e:
            print(e)
            print("Sorry, It is not equal.")


def get_bin_files(input_folder):
    bin_files = []
    for root, folder, files in os.walk(input_folder):
        for file in sorted(files):
            if file.endswith(".bin"):
                bin_files.append(os.path.join(root, file))
    return bin_files


if __name__ == "__main__":
    parse = argparse.ArgumentParser(description="it's a script to compare om result with python result.")
    parse.add_argument("--om", type=str, required=True, help="om result")
    parse.add_argument("--py", type=str, required=True, help="python result")
    parse.add_argument("--atol", type=float, default=1e-2, help="atol value")
    args = parse.parse_args()

    runs(args.om, args.py, args.atol)
