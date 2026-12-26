#!/usr/bin/env python3
"""
Flexible Kaggle Dataset Loader
Downloads and loads any Kaggle dataset containing .npy files.
Supports multiple datasets without hardcoded filenames.
"""

import os
import shutil
import subprocess
import pty
import select
import time
import numpy as np

# --- Constants ---
DEFAULT_BASE_INPUT_PATH = '/kaggle/kaggle_datasets'
DEFAULT_KAGGLE_JSON = 'kaggle.json'


def setup_kaggle_credentials(kaggle_json_path=DEFAULT_KAGGLE_JSON):
    """
    Set up Kaggle API credentials in ~/.kaggle/kaggle.json.
    """
    if not os.path.exists(kaggle_json_path):
        raise FileNotFoundError(
            f"'{kaggle_json_path}' not found. Please place it in the working directory."
        )

    kaggle_dir = os.path.expanduser('~/.kaggle')
    os.makedirs(kaggle_dir, exist_ok=True)
    dest = os.path.join(kaggle_dir, 'kaggle.json')
    shutil.copy(kaggle_json_path, dest)
    os.chmod(dest, 0o600)
    print("✅ Kaggle credentials set up successfully.")


def ensure_directories(dataset_input_path):
    """
    Ensure clean directory structure for dataset.
    Unmounts and recreates input directory. Creates symlink to '../input'.
    """
    # Unmount if previously mounted (common in Kaggle/Colab)
    subprocess.run(f"umount {dataset_input_path} 2> /dev/null", shell=True, check=False)
    shutil.rmtree(dataset_input_path, ignore_errors=True)
    os.makedirs(dataset_input_path, 0o777, exist_ok=True)
    print(f"✅ Directory '{dataset_input_path}' created and cleaned.")

    # Create symlink for compatibility with Kaggle-style paths
    symlink_path = os.path.join("..", "input")
    try:
        os.symlink(dataset_input_path, symlink_path, target_is_directory=True)
        print(f"✅ Symlink created: {symlink_path} → {dataset_input_path}")
    except FileExistsError:
        pass


def download_with_progress(download_command, cwd=None, timeout=3600):
    """
    Run shell command with pseudo-TTY to capture live progress output.
    Waits for process to complete. Raises on error.
    """
    print("⬇️  Downloading dataset...")
    master, slave = pty.openpty()
    process = subprocess.Popen(
        download_command,
        shell=True,
        stdin=slave,
        stdout=slave,
        stderr=slave,
        cwd=cwd,
        close_fds=True
    )
    os.close(slave)

    last_output_time = time.time()
    try:
        while True:
            r, _, _ = select.select([master], [], [], 0.1)
            if r:
                try:
                    output = os.read(master, 1024).decode('utf-8', errors='replace')
                    if output:
                        print(output, end='', flush=True)
                        last_output_time = time.time()
                except OSError:
                    break
            elif time.time() - last_output_time > timeout:
                raise TimeoutError(f"No output for {timeout} seconds. Killing process.")
            if process.poll() is not None:
                break
    finally:
        os.close(master)
        ret = process.wait()

    if ret != 0:
        raise subprocess.CalledProcessError(ret, download_command)


def download_dataset(dataset_name, version, download_path):
    """
    Download specific version of a Kaggle dataset using CLI.
    Assumes dataset is under 'omarmkamel/{dataset_name}'.
    """
    full_dataset_id = f"omarmkamel/{dataset_name}/{version}"
    download_command = f"kaggle datasets download -d {full_dataset_id} --path {download_path} --unzip"

    print(f"📦 Downloading: {full_dataset_id}")
    download_with_progress(download_command)
    print()  # newline after progress bar


def load_all_npy_files(data_path):
    """
    Load all .npy files in the given directory.
    Returns a dict: {filename_without_extension: loaded_array}
    """
    print(f"📂 Loading all .npy files from: {data_path}")
    npy_files = [f for f in os.listdir(data_path) if f.endswith('.npy')]

    if not npy_files:
        raise FileNotFoundError(f"No .npy files found in {data_path}")

    data = {}
    for filename in sorted(npy_files):
        name = os.path.splitext(filename)[0]  # Remove '.npy'
        filepath = os.path.join(data_path, filename)
        data[name] = np.load(filepath, allow_pickle=True)
        shape = data[name].shape
        dtype = data[name].dtype
        print(f"  ✅ '{name}' loaded - shape: {shape}, dtype: {dtype}")

    print(f"✅ Total {len(data)} .npy files loaded.")
    return data


def show_data_summary(data_dict):
    """
    Print summary of all loaded arrays — works with any keys.
    """
    print("\n📊 --- Data Summary ---")
    for name, arr in data_dict.items():
        if arr.dtype.kind in 'ui':  # integer (labels, classes)
            print(f"{name}: {arr.shape}, {arr.dtype}, range [{arr.min():.3f}, {arr.max():.3f}]")
        elif arr.dtype.kind == 'f':  # float (images, features)
            print(f"{name}: {arr.shape}, {arr.dtype}, range [{arr.min():.3f}, {arr.max():.3f}]")
        else:  # other types
            print(f"{name}: {arr.shape}, {arr.dtype}")


def load_dataset(
    dataset_name,
    version,
    base_input_path=DEFAULT_BASE_INPUT_PATH,
    force_download=False,
    skip_download_if_exists=True
):
    """
    Download a Kaggle dataset and return its local path.

    Parameters:
        dataset_name (str): Dataset name under omarmkamel/ (e.g. 'isprs-models')
        version (int): Version number to download
        base_input_path (str): Base directory for all datasets
        force_download (bool): Always re-download even if directory exists
        skip_download_if_exists (bool): Skip download when directory is non-empty

    Returns:
        str: Path to the downloaded dataset directory
    """
    print(f"🚀 Preparing dataset: '{dataset_name}', version: {version}")

    setup_kaggle_credentials()

    dataset_input_path = os.path.join(base_input_path, dataset_name)

    files_exist = (
        os.path.exists(dataset_input_path) and
        len(os.listdir(dataset_input_path)) > 0
    )

    should_download = force_download or not (files_exist and skip_download_if_exists)

    if should_download:
        print("📥 Downloading dataset...")
        ensure_directories(dataset_input_path)
        download_dataset(dataset_name, version, dataset_input_path)
    else:
        print("📂 Using existing dataset files.")

    print(f"\n🎉 Dataset '{dataset_name}/v{version}' ready at: {dataset_input_path}")
    return dataset_input_path

###############

def load_heterogeneous_npz_dataset(dataset_name, version, base_input_path=DEFAULT_BASE_INPUT_PATH):
    """
    Load a heterogeneous dataset stored as a single .npz file in a Kaggle dataset.
    Assumes the .npz file is the only/main data file in the dataset folder.
    
    Returns:
        dict: {
            'images_list': [img0, img1, ...],
            'masks_list': [mask0, mask1, ...]
        }
    """
    print(f"🚀 Loading heterogeneous dataset: '{dataset_name}', version: {version}")
    
    # Setup Kaggle credentials (reuse existing function)
    setup_kaggle_credentials()
    
    # Define path
    dataset_input_path = os.path.join(base_input_path, dataset_name)
    
    # Check if already downloaded
    npz_files = [f for f in os.listdir(dataset_input_path) if f.endswith('.npz')] if os.path.exists(dataset_input_path) else []
    
    if not npz_files:
        print("📥 Downloading dataset (no .npz found locally)...")
        ensure_directories(dataset_input_path)
        download_dataset(dataset_name, version, dataset_input_path)
        npz_files = [f for f in os.listdir(dataset_input_path) if f.endswith('.npz')]
    
    if not npz_files:
        raise FileNotFoundError(f"No .npz file found in dataset '{dataset_name}' after download")
    
    if len(npz_files) > 1:
        print(f"⚠️  Multiple .npz files found: {npz_files}. Using first one: {npz_files[0]}")
    
    npz_filename = npz_files[0]
    npz_path = os.path.join(dataset_input_path, npz_filename)
    
    print(f"📂 Loading: {npz_path}")
    data = np.load(npz_path)
    keys = list(data.keys())
    
    # Extract image and mask keys
    image_keys = sorted([k for k in keys if k.startswith('image_')], 
                       key=lambda x: int(x.split('_')[1]))
    mask_keys = sorted([k for k in keys if k.startswith('mask_')], 
                      key=lambda x: int(x.split('_')[1]))
    
    if len(image_keys) != len(mask_keys):
        raise ValueError(f"Mismatch: {len(image_keys)} images vs {len(mask_keys)} masks")
    
    images_list = [data[k] for k in image_keys]
    masks_list = [data[k] for k in mask_keys]
    
    data.close()
    
    # Print summary
    print(f"✅ Loaded {len(images_list)} image-mask pairs from '{npz_filename}'")
    for i in range(min(3, len(images_list))):
        print(f"  Pair {i}: image {images_list[i].shape} | mask {masks_list[i].shape}")
    
    return {
        'images_list': images_list,
        'masks_list': masks_list
    }

def load_heterogeneous_npz(data_path, npz_filename="Vaihingen_Raw_Images_Masks.npz"):
    """
    Load heterogeneous image-mask pairs from a .npz file.
    Expects keys like 'image_0', 'mask_0', 'image_1', 'mask_1', etc.
    
    Returns:
        dict: {
            'images_list': [img0, img1, ...],
            'masks_list': [mask0, mask1, ...]
        }
    """
    npz_path = os.path.join(data_path, npz_filename)
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Expected .npz file not found: {npz_path}")
    
    print(f"📂 Loading heterogeneous dataset from: {npz_path}")
    data = np.load(npz_path)
    keys = list(data.keys())
    
    # Extract indices from image keys
    image_keys = sorted([k for k in keys if k.startswith('image_')], 
                       key=lambda x: int(x.split('_')[1]))
    mask_keys = sorted([k for k in keys if k.startswith('mask_')], 
                      key=lambda x: int(x.split('_')[1]))
    
    if len(image_keys) != len(mask_keys):
        raise ValueError("Mismatch between number of images and masks in .npz file")
    
    # Reconstruct lists
    images_list = [data[k] for k in image_keys]
    masks_list = [data[k] for k in mask_keys]
    
    # Print summary
    print(f"  ✅ Loaded {len(images_list)} image-mask pairs")
    for i in range(min(3, len(images_list))):  # Show first 3
        print(f"    Pair {i}: image {images_list[i].shape} | mask {masks_list[i].shape}")
    if len(images_list) > 3:
        print(f"    ... and {len(images_list) - 3} more pairs")
    
    data.close()
    return {
        'images_list': images_list,
        'masks_list': masks_list
    }