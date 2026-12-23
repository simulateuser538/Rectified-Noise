import argparse
import os
import zipfile
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image
from tqdm import tqdm


def _write_npz(files, output_path, image_size=None):
    if not files:
        raise ValueError("No images to pack")
    if image_size is None:
        with Image.open(files[0]) as image:
            width, height = image.size
    else:
        width = height = image_size
    shape = (len(files), height, width, 3)
    header = dict(descr=np.dtype(np.uint8).str, fortran_order=False, shape=shape)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as temp:
        try:
            with zipfile.ZipFile(temp, "w") as archive:
                with archive.open("arr_0.npy", "w", force_zip64=True) as array:
                    np.lib.format.write_array_header_1_0(array, header)
                    for path in tqdm(files, desc="Building .npz file from samples"):
                        with Image.open(path) as image:
                            if image.size != (width, height):
                                if image_size is None:
                                    raise ValueError(f"Unexpected image size for {path}: {image.size}")
                                image = image.resize((width, height), Image.LANCZOS)
                            array.write(image.convert("RGB").tobytes())
            temp.close()
            os.replace(temp.name, output)
        except BaseException:
            Path(temp.name).unlink(missing_ok=True)
            raise
    print(f"Saved .npz file to {output} [shape={shape}].")
    return str(output)


def create_npz_from_sample_folder(sample_dir, num=50_000):
    paths = [Path(sample_dir) / f"{i:06d}.png" for i in range(num)]
    return _write_npz(paths, f"{sample_dir}.npz")


def create_npz_from_image_folder_custom(image_folder_path, output_path, image_size=None):
    files = sorted(path for path in Path(image_folder_path).iterdir()
                   if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"})
    return _write_npz(files, output_path, image_size)


def create_npz_from_image_folder(image_folder_path):
    return create_npz_from_image_folder_custom(image_folder_path, f"{Path(image_folder_path)}.npz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_folder", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--image-size", type=int)
    args = parser.parse_args()
    folder = args.image_folder.resolve()
    output = (args.output_dir or folder.parent) / f"{folder.name}.npz"
    create_npz_from_image_folder_custom(folder, output, args.image_size)
