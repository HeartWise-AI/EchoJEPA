import os
import cv2
import boto3
import pandas as pd
import argparse
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlparse

# Settings
TARGET_SIZE = (224, 224)
NUM_THREADS = 16
SPLITS = ('train', 'val', 'test')
VIEW_DIR = 'a4c'

def get_s3_bucket_key(s3_uri):
    parsed = urlparse(s3_uri)
    return parsed.netloc, parsed.path.lstrip('/')

def open_child_dir(parent_fd, name):
    # Resolved relative to parent_fd and never through a symlink, so the result stays under it.
    try:
        os.mkdir(name, dir_fd=parent_fd)
    except FileExistsError:
        pass
    return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)

def process_video(s3_uri, split_name, output_fd):
    try:
        if split_name not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split_name!r}")

        bucket, key = get_s3_bucket_key(s3_uri)
        filename = key.split('/')[-1]
        if filename in ('', '.', '..'):
            raise ValueError(f"no file name in {s3_uri!r}")

        split_fd = open_child_dir(output_fd, split_name)
        try:
            save_fd = open_child_dir(split_fd, VIEW_DIR)
        finally:
            os.close(split_fd)

        try:
            try:
                os.stat(filename, dir_fd=save_fd, follow_symlinks=False)
                return 1 # Skipped count
            except FileNotFoundError:
                pass

            with tempfile.TemporaryDirectory() as work_dir:
                local_input = os.path.join(work_dir, 'input')
                local_output = os.path.join(work_dir, 'output' + os.path.splitext(filename)[1])

                s3 = boto3.client('s3')
                s3.download_file(bucket, key, local_input)

                cap = cv2.VideoCapture(local_input)
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(local_output, fourcc, 30.0, TARGET_SIZE)

                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frame_resized = cv2.resize(frame, TARGET_SIZE)
                    out.write(frame_resized)

                cap.release()
                out.release()

                with open(local_output, 'rb') as src:
                    dst_fd = os.open(filename, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                                     0o666, dir_fd=save_fd)
                    with os.fdopen(dst_fd, 'wb') as dst:
                        shutil.copyfileobj(src, dst)
        finally:
            os.close(save_fd)

        return 1 # Success count

    except Exception as e:
        # Print error but don't crash the worker
        print(f"Error processing {s3_uri}: {str(e)}")
        return 0 # Fail count

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-dir', type=str, default='/opt/ml/processing/input')
    parser.add_argument('--output-dir', type=str, default='/opt/ml/processing/output')
    args = parser.parse_args()

    # 1. Read CSV
    input_files = [f for f in os.listdir(args.input_dir) if f.endswith('.csv')]
    if not input_files:
        print("No CSV found.")
        exit(1)

    chunk_file = os.path.join(args.input_dir, input_files[0])
    df = pd.read_csv(chunk_file, header=None, names=['s3_uri', 'split'])

    os.makedirs(args.output_dir, exist_ok=True)
    output_fd = os.open(args.output_dir, os.O_RDONLY | os.O_DIRECTORY)

    total_videos = len(df)
    print(f"Starting processing on {total_videos} videos with {NUM_THREADS} threads...")

    # 2. Parallel Execution with Clean Logging
    completed = 0
    start_time = time.time()
    log_interval = 500 # Log every 500 videos

    with ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
        # Submit all jobs
        futures = [
            executor.submit(process_video, row.s3_uri, row.split, output_fd)
            for row in df.itertuples()
        ]

        # Monitor as they finish
        for f in as_completed(futures):
            result = f.result()
            completed += result

            # Print status every 'log_interval'
            if completed % log_interval == 0:
                elapsed = time.time() - start_time
                rate = completed / elapsed
                percent = (completed / total_videos) * 100
                remaining = (total_videos - completed) / rate if rate > 0 else 0

                print(f"Progress: {completed}/{total_videos} ({percent:.1f}%) | "
                      f"Rate: {rate:.1f} vid/s | ETA: {remaining/60:.1f} min")

    print(f"Chunk Complete. Total time: {(time.time() - start_time)/60:.2f} min")
