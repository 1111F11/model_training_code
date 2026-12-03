import os
from PIL import Image

def get_image_paths(folder):
    """Get a sorted list of image paths from the given folder."""
    return sorted([os.path.join(folder, fname) for fname in os.listdir(folder) if fname.lower().endswith(('png', 'jpg', 'jpeg'))])

def concatenate_images(image1_path, image2_path):
    """Concatenate two images horizontally."""
    image1 = Image.open(image1_path)
    image2 = Image.open(image2_path)

    # Ensure images have the same height
    if image1.height != image2.height:
        raise ValueError(f"Image heights do not match: {image1_path} ({image1.height}), {image2_path} ({image2.height})")

    # Create a new image with width = sum of both widths and height = max of both heights
    concatenated_image = Image.new('RGB', (image1.width + image2.width, max(image1.height, image2.height)))
    
    # Paste images side by side
    concatenated_image.paste(image1, (0, 0))
    concatenated_image.paste(image2, (image1.width, 0))
    
    return concatenated_image

def save_concatenated_images(folder1, folder2, output_folder):
    """Concatenate images from two folders and save them to the output folder."""
    os.makedirs(output_folder, exist_ok=True)

    folder1_paths = get_image_paths(folder1)
    folder2_paths = get_image_paths(folder2)

    # Create a dictionary for quick lookup of images in folder2 by their base filename
    folder2_dict = {os.path.splitext(os.path.basename(path))[0]: path for path in folder2_paths}

    for image1_path in folder1_paths:
        base_name = os.path.splitext(os.path.basename(image1_path))[0]
        if base_name in folder2_dict:
            image2_path = folder2_dict[base_name]
            concatenated_image = concatenate_images(image1_path, image2_path)
            output_path = os.path.join(output_folder, os.path.basename(image1_path))
            concatenated_image.save(output_path)
            print(f"Saved concatenated image: {output_path}")
        else:
            print(f"No matching image for {image1_path} in folder2.")


# Example usage
folder1 = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/tlr2d_mutilclass_5.22_mixed_night'
folder2 = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/tlr2d_mutilclass_5.22_night'
output_folder = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/compare'

save_concatenated_images(folder1, folder2, output_folder)
