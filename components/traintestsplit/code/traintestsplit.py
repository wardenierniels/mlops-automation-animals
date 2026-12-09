import os
import argparse
import logging
from glob import glob
import math
import shutil

def copy_files(files, destination_folder):
    os.makedirs(destination_folder, exist_ok=True)
    for file in files:
        shutil.copy(file, os.path.join(destination_folder, os.path.basename(file)))

def main():
    """Main function of the script."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--animals", nargs="+", help="All animals to split")
    parser.add_argument("--data", nargs="+", help="Path to input data folders")
    parser.add_argument("--training_data_output", type=str, help="Path to training output data")
    parser.add_argument("--testing_data_output", type=str, help="Path to testing output data")
    parser.add_argument("--split_size", type=int, help="Percentage to use for testing")
    args = parser.parse_args()

    print(" ".join(f"{k}={v}" for k, v in vars(args).items()))

    train_test_split_ratio = args.split_size / 100

    for animal, data_folder in zip(args.animals, args.data):
        files = glob(os.path.join(data_folder, "*.jpg"))
        nr_files = len(files)
        split_index = math.ceil(nr_files * train_test_split_ratio)

        test_files = files[:split_index]
        train_files = files[split_index:]

        print(f"Processing {animal}: {len(train_files)} train, {len(test_files)} test")

        copy_files(test_files, os.path.join(args.testing_data_output, animal))
        copy_files(train_files, os.path.join(args.training_data_output, animal))

if __name__ == "__main__":
    main()
